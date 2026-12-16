"""Test the Studio command compiler without a model, GPU or inference runtime."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio


class RocmImageTests(unittest.TestCase):
    def setUp(self):
        self.doc = {
            'backend': 'rocm', 'gpu_cc': 0, 'tela_version': '0.1.0-rocm',
            'vram_total_gb': 16, 'vram_free_gb': 15, 'tela_caps': {'ram_budget': True},
            'capabilities': {'inpaint': True, 'dit_quant': ['w4a8', 'int8']},
        }
        self.scan = {
            'available_dit': [
                {'filename': 'h3_ref2va_int8.safetensors', 'role': 'ref2va', 'precision': 'int8'},
                {'filename': 'h3_image_int4.safetensors', 'role': 'image', 'precision': 'int4'},
                {'filename': 'h3_image_int8.safetensors', 'role': 'image', 'precision': 'int8'},
                {'filename': 'h3_image_w4a8.safetensors', 'role': 'image', 'precision': 'w4a8'},
            ],
            'available_text_encoders': [
                {'filename': 'qwen_int4.safetensors', 'precision': 'w4a8'},
                {'filename': 'qwen_int8.safetensors', 'precision': 'int8'},
            ],
            'available_image_vaes': [{'filename': 'minimax_h3_image_vae_fp16.safetensors'}],
            'available_loras': [{'filename': 'pika_ref2va.safetensors', 'role': 'ref2va'}],
            'catalog': [{'id': k, 'installed': True} for k in ('video_vae_int8', 'audio_vae_fp32')],
        }
        self.fields = dict(prompt='绿色沙发', aspect='custom', size='512x512', lora='auto',
                           canvas_path='底图.png', mask_path='蒙版.png', mask_invert=True,
                           mask_grow=4, mask_feather=8, denoise=0.75, diff_diffusion='on')

    def plan(self, **kwargs):
        req = studio.ImageGenReq(**(self.fields | kwargs))
        with patch.object(studio, 'scan_models_directory', return_value=self.scan):
            return studio.compile_image_plan(req, {'models_dir': 'models', 'comfyui_fallback': False}, self.doc)

    def test_native_canvas_with_ordered_references(self):
        plan = self.plan(ref_images=['一.png', '二.png'])
        self.assertTrue(plan['ok'], plan['conflicts'])
        self.assertFalse(plan['model_conflicts'])
        self.assertEqual(plan['effective']['image_submode'], 'inpaint')
        cmd = plan['cmd']
        for flag, value in [('--checkpoint', 'h3_image_w4a8.safetensors'), ('--text-encoder', 'qwen_int8.safetensors'),
                            ('--canvas', '底图.png'), ('--mask', '蒙版.png:invert:grow=4:feather=8'),
                            ('--diff-diffusion', 'on'), ('--denoise', '0.75'), ('--size', '512x512')]:
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertEqual([cmd[i+1] for i, flag in enumerate(cmd) if flag == '--ref'], ['一.png:0.92mp', '二.png:0.92mp'])
        self.assertIn('text=int8', cmd)
        self.assertFalse({'--lora', '--facefix', '--knots'} & set(cmd))

    def test_capability_and_protected_pixel_guards(self):
        for cid, changes in [('rocm_no_facefix', {'facefix': True}), ('rocm_no_color_match', {'color_match': 'reinhard'}),
                             ('rocm_canvas_size', {'size': '3072x2048'}), ('rocm_image_refs', {'ref_images': ['a.png'] * 5}),
                             ('rocm_image_text', {'text_encoder': 'qwen_int4.safetensors'}),
                             ('rocm_image_model', {'checkpoint': 'h3_image_int4.safetensors'}),
                             ('rocm_image_lora', {'lora': 'pika_ref2va.safetensors'}),
                             ('rocm_image_vae', {'image_vae': 'off'}), ('rocm_mask_radius', {'mask_grow': -1})]:
            with self.subTest(cid=cid):
                plan = self.plan(expert_override=True, **changes)
                self.assertIn(cid, {c['id'] for c in plan['conflicts'] if c['hard'] and c['severity'] == 'error'})
        self.doc['hip_device_ok'] = False
        self.assertIn('rocm_device_missing', {c['id'] for c in self.plan()['conflicts']})
        self.doc['hip_device_ok'] = True
        del self.doc['capabilities']['inpaint']
        self.assertIn('rocm_canvas_missing', {c['id'] for c in self.plan()['conflicts']})
        self.assertTrue(self.plan(canvas_path='', mask_path='')['ok'])

    def test_large_native_presets_preserve_output_and_reference_order(self):
        self.doc['capabilities'].update(image_max_edit_patches=16384, image_canvas_max_side=6144,
                                        image_chunking=True)
        for aspect in ['9:16', '3:4', '4:3', '16:9', '21:9', '1:1']:
            for mp in ['4mp', '8mp', '16mp']:
                size = studio.IMAGE_SIZE_MAP[aspect, mp]
                for canvas, refs in [(False, []), (False, ['a.png']), (False, ['a.png', 'b.png']),
                                     (True, []), (True, ['a.png', 'b.png', 'c.png', 'd.png'])]:
                    with self.subTest(size=size, canvas=canvas, refs=len(refs)):
                        p = self.plan(aspect=aspect, megapixels=mp, ref_images=refs,
                                      **({} if canvas else dict(canvas_path='', mask_path='')))
                        self.assertTrue(p['ok'], p['conflicts'])
                        cmd = p['cmd']
                        self.assertEqual(cmd[cmd.index('--size')+1], size)
                        self.assertEqual([cmd[i+1].split(':')[0] for i,x in enumerate(cmd) if x == '--ref'], refs)
                        self.assertEqual('--canvas' in cmd, canvas)
                        self.assertNotIn('--upscaler', cmd)

    def test_image_size_gates_follow_installed_engine(self):
        def errors(**kw):
            return {x['id'] for x in self.plan(expert_override=True, **kw)['conflicts'] if x['hard']}
        plain = dict(canvas_path='', mask_path='')
        for invalid in (None, 0, -1, True, '16384'):
            self.doc['capabilities']['image_max_edit_patches'] = invalid
            self.assertIn('rocm_edit_size', errors(size='2144x3808', ref_images=['a.png'], **plain))
            self.assertIn('rocm_canvas_size', errors(size='4096x4096'))
            self.assertNotIn('rocm_edit_size', errors(size='1536x2720', ref_images=['a.png'], **plain))
        self.doc['capabilities'].update(image_max_edit_patches=16384, image_canvas_max_side=6144)
        self.assertIn('rocm_edit_size', errors(size='4128x4096', ref_images=['a.png'], **plain))
        self.assertIn('rocm_canvas_size', errors(size='4128x4096'))
        self.assertNotIn('rocm_edit_size', errors(size='4128x4096', **plain))
        self.assertIn('rocm_image_upscale', errors(size='4096x4096', upscaler='seedvr2'))

    def test_image_attention_auto_and_explicit_overrides(self):
        self.doc['capabilities']['image_attention_default'] = 'bf16-wmma'
        for mode in ['auto', 'bf16', 'bf16-wmma', 'bf16-compensated', 'int8']:
            with self.subTest(mode=mode):
                p = self.plan(attn_quant=mode)
                self.assertTrue(p['ok'], p['conflicts'])
                self.assertEqual([x for x in p['cmd'] if x.startswith('attn=')],
                                 [] if mode == 'auto' else [f'attn={mode}'])

    def test_engine_formats_and_missing_models(self):
        self.doc['capabilities']['dit_quant'] = ['int8']
        self.assertEqual(self.plan()['effective']['ckpt_precision'], 'int8')
        self.scan['available_dit'] = self.scan['available_dit'][:2]
        self.scan['available_text_encoders'].pop()
        plan = self.plan()
        self.assertTrue({'rocm_image_model', 'rocm_image_text'} <= {c['id'] for c in plan['conflicts']})
        self.assertNotIn('h3_ref2va_int8.safetensors', plan['cmd'])

    def test_cuda_keeps_ref2va_and_facefix(self):
        self.doc.update(backend='cuda', gpu_cc=89, tela_version='0.5.20')
        plan = self.plan(facefix=True, color_match='reinhard')
        self.assertTrue(plan['ok'], plan['conflicts'])
        self.assertEqual(plan['effective']['ckpt_role'], 'ref2va')
        self.assertEqual(plan['effective']['lora'], 'pika_ref2va.safetensors')
        self.assertIn('--facefix', plan['cmd'])

    def test_rocm_update_compat_uses_business_layer_without_changing_updater(self):
        with patch.object(studio, '_tela_binary_is_rocm', return_value=True):
            meta = studio._build_update_local_meta(
                {}, {'tela_version': '0.1.0-rocm', 'tela_exists': True})
            compat = meta['tela_compat']
            self.assertEqual(compat['status'], 'rocm_local')
            self.assertEqual(compat['backend'], 'rocm')
            self.assertEqual(compat['local_version'], '0.1.0-rocm')
            self.assertEqual(compat['min_version'], '')
            self.assertEqual(compat['best_version'], '')
            missing = studio._evaluate_tela_compatibility(
                '', False, min_tela_version='0.5.1', best_tela_version='0.5.22')
            self.assertEqual(missing['status'], 'missing')
            self.assertEqual(missing['backend'], 'rocm')
            self.assertIn('ROCm', missing['summary'])

    def test_image_readiness_stays_gated_while_bundle_resolves_all_features(self):
        caps = self.doc['capabilities']
        self.scan.update(ready_for_video=True, ready_for_swap=True, ready_for_upscale=True, catalog=[])
        studio._rocm_image_status(self.scan, caps)
        self.assertTrue(self.scan['ready_for_image'])
        for task in ('video', 'swap', 'upscale'):
            self.assertFalse(self.scan['ready_for_' + task])
        self.scan['available_text_encoders'].pop()
        studio._rocm_image_status(self.scan, caps)
        self.assertFalse(self.scan['ready_for_image'])
        core = ['qwen3vl_int8', 'video_vae_int8', 'audio_vae_fp32', 'image_vae_2d']
        self.assertEqual(studio.build_bundle_model_ids('w4a8', ['image'], rocm=True), core + ['dit_image_w4a8'])
        self.assertEqual(studio.build_bundle_model_ids('int8', ['image'], rocm=True), core + ['dit_image_int8'])
        expected = {
            'swap': ['dit_ref2va_int4', 'lora_pika_ref2va_6step'],
            'video': ['dit_fl2va_int4', 'lora_lightx2v_fl2va_8step'],
            'remake': ['dit_viggle_remake_swap_int4', 'dit_viggle_remake_edit_int4'],
        }
        for prec in ('w4a8', 'int8'):
            for style, tail in expected.items():
                self.assertEqual(studio.build_bundle_model_ids(prec, [style], rocm=True), core + tail, (prec, style))
        self.assertEqual(studio.build_bundle_model_ids('w4a8', ['upscale_relayvsr'], rocm=True),
                         ['relayvsr_x2_dit', 'relayvsr_x2_vae'])
        self.assertEqual(studio.build_bundle_model_ids('w4a8', ['upscale_relayvsr_x4'], rocm=True),
                         ['relayvsr_x4_dit', 'relayvsr_x4_vae'])
        self.assertEqual(studio.build_bundle_model_ids('int8', ['latent_upscaler_lms', 'controlnet_v2'], rocm=True),
                         ['latent_upscaler_lms_v01', 'controlnet_union_v2_int8'])
        combo = studio.build_bundle_model_ids(
            'int8', ['swap', 'image', 'video', 'remake', 'upscale_relayvsr', 'upscale_relayvsr_x4'], rocm=True)
        self.assertEqual(combo, core + [
            'dit_ref2va_int4', 'lora_pika_ref2va_6step', 'dit_image_int8', 'dit_fl2va_int4',
            'lora_lightx2v_fl2va_8step', 'dit_viggle_remake_swap_int4', 'dit_viggle_remake_edit_int4',
            'relayvsr_x2_dit', 'relayvsr_x2_vae', 'relayvsr_x4_dit', 'relayvsr_x4_vae',
        ])
        self.assertEqual(len(combo), len(set(combo)))
        self.assertFalse(any('nvfp4' in mid for mid in combo))
        with self.assertRaises(ValueError):
            studio.build_bundle_model_ids('int4', ['image'], rocm=True)

    def test_local_dit_is_not_queued_or_counted_as_a_download(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, 'load_config', return_value={'models_dir': tmp}), \
             patch.object(studio, 'save_config') as save, patch.object(studio, 'set_persistent_env_models'), \
             patch.object(studio, 'run_tela_doctor', return_value=self.doc), \
             patch.object(studio, 'scan_models_directory', return_value=self.scan), \
             patch.object(studio.TASKS, 'start_task') as start:
            with self.assertRaises(studio.HTTPException):
                studio.api_download_models(studio.DownloadReq(model_ids=['dit_image_w4a8']))
            with self.assertRaises(studio.HTTPException):
                studio.api_download_bundle(studio.DownloadBundleReq(precision='int4', playstyles=['swap']))
            save.assert_not_called()
            start.assert_not_called()
            result = studio.api_download_bundle(studio.DownloadBundleReq(precision='w4a8', playstyles=['image']))
            self.assertEqual(result['local_model_ids'], ['dit_image_w4a8'])
            self.assertEqual(result['model_ids'], ['qwen3vl_int8', 'image_vae_2d'])
            self.assertEqual(start.call_args.args[3], result['model_ids'])

    def test_download_services_queue_rocm_combinations_and_single_ids(self):
        doc = dict(self.doc, backend='rocm', recommended_precision='w4a8',
                   capabilities={'inpaint': True, 'dit_quant': ['w4a8', 'int8']})
        scan = {'catalog': [
            {'id': 'qwen3vl_int8', 'installed': True},
            {'id': 'video_vae_int8', 'installed': False},
            {'id': 'audio_vae_fp32', 'installed': True},
            {'id': 'image_vae_2d', 'installed': False},
            {'id': 'dit_ref2va_int4', 'installed': True},
            {'id': 'lora_pika_ref2va_6step', 'installed': False},
            {'id': 'dit_image_int8', 'installed': False},
            {'id': 'dit_fl2va_int4', 'installed': False},
            {'id': 'lora_lightx2v_fl2va_8step', 'installed': False},
            {'id': 'dit_viggle_remake_swap_int4', 'installed': False},
            {'id': 'dit_viggle_remake_edit_int4', 'installed': True},
            {'id': 'relayvsr_x2_dit', 'installed': False},
            {'id': 'relayvsr_x2_vae', 'installed': False},
        ]}
        started = []
        def fake_start(kind, title, fn, *args):
            started.append({'kind': kind, 'title': title, 'fn': fn, 'args': args})
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / 'models'
            mdir.mkdir()
            cfg = {'models_dir': str(mdir), 'model_download_source': 'auto'}
            with patch.object(studio, 'load_config', return_value=cfg), \
                 patch.object(studio, 'save_config'), \
                 patch.object(studio, 'set_persistent_env_models') as set_env, \
                 patch.object(studio, 'run_tela_doctor', return_value=doc), \
                 patch.object(studio, 'scan_models_directory', return_value=scan), \
                 patch.object(studio.TASKS, 'start_task', side_effect=fake_start):
                res = studio.api_download_bundle(studio.DownloadBundleReq(
                    path=str(mdir), precision='int8',
                    playstyles=['swap', 'image', 'video', 'remake', 'upscale_relayvsr'],
                    download_source='hf_mirror'))
                expected = [
                    'video_vae_int8', 'image_vae_2d', 'lora_pika_ref2va_6step', 'dit_fl2va_int4',
                    'lora_lightx2v_fl2va_8step', 'dit_viggle_remake_swap_int4', 'relayvsr_x2_dit',
                    'relayvsr_x2_vae',
                ]
                self.assertEqual(res['model_ids'], expected)
                self.assertEqual(res['local_model_ids'], ['dit_image_int8'])
                self.assertEqual(res['queued_models'], len(expected))
                self.assertEqual(res['precision'], 'int8')
                self.assertEqual(res['download_source'], 'hf_mirror')
                self.assertEqual(started[-1]['args'][0], expected)
                self.assertEqual(started[-1]['args'][1], mdir)
                self.assertEqual(started[-1]['args'][3], 'hf_mirror')
                self.assertIn('INT8', started[-1]['title'])
                set_env.assert_called_once_with(str(mdir))
                self.assertEqual(cfg['model_download_source'], 'hf_mirror')
                self.assertTrue(cfg['onboarding_done'])

                res_single = studio.api_download_models(studio.DownloadReq(
                    model_ids=['dit_fl2va_int4', 'dit_fl2va_int4', 'dit_viggle_remake_edit_int4'],
                    download_source='modelscope'))
                self.assertEqual(res_single, {'ok': True, 'download_source': 'modelscope'})
                self.assertEqual(started[-1]['args'][0], ['dit_fl2va_int4', 'dit_viggle_remake_edit_int4'])
                self.assertEqual(started[-1]['args'][3], 'modelscope')
                self.assertEqual(cfg['model_download_source'], 'modelscope')

                before = len(started)
                with self.assertRaises(studio.HTTPException):
                    studio.api_download_bundle(studio.DownloadBundleReq(path=str(mdir), precision='int4', playstyles=['swap']))
                with self.assertRaises(studio.HTTPException):
                    studio.api_download_models(studio.DownloadReq(model_ids=['dit_image_w4a8']))
                self.assertEqual(len(started), before)

    def test_rocm_bundle_auto_precision_falls_back_to_engine_formats(self):
        doc = dict(self.doc, backend='rocm', capabilities={'inpaint': True, 'dit_quant': ['int8']})
        scan = {'catalog': []}
        started = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, 'load_config', return_value={'models_dir': tmp, 'model_download_source': 'auto'}), \
             patch.object(studio, 'save_config'), \
             patch.object(studio, 'set_persistent_env_models'), \
             patch.object(studio, 'run_tela_doctor', return_value=doc), \
             patch.object(studio, 'scan_models_directory', return_value=scan), \
             patch.object(studio.TASKS, 'start_task', side_effect=lambda *a: started.append(a)):
            res = studio.api_download_bundle(studio.DownloadBundleReq(path=tmp, precision='auto', playstyles=['image']))
            self.assertEqual(res['precision'], 'int8')
            self.assertEqual(res['model_ids'], [
                'qwen3vl_int8', 'video_vae_int8', 'audio_vae_fp32', 'image_vae_2d',
            ])
            self.assertEqual(res['local_model_ids'], ['dit_image_int8'])

    def test_rocm_downloads_resolve_catalog_precision_without_inference_advertisement(self):
        doc = dict(self.doc, backend='rocm', recommended_precision='auto',
                   capabilities={'inpaint': True, 'dit_quant': []})
        scan = {'catalog': []}
        started = []

        def fake_start(kind, title, fn, *args):
            started.append(args)

        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, 'load_config', return_value={'models_dir': tmp, 'model_download_source': 'auto'}), \
             patch.object(studio, 'save_config'), \
             patch.object(studio, 'set_persistent_env_models'), \
             patch.object(studio, 'run_tela_doctor', return_value=doc), \
             patch.object(studio, 'scan_models_directory', return_value=scan), \
             patch.object(studio.TASKS, 'start_task', side_effect=fake_start):
            core = ['qwen3vl_int8', 'video_vae_int8', 'audio_vae_fp32', 'image_vae_2d']
            video_tail = ['dit_fl2va_int4', 'lora_lightx2v_fl2va_8step']
            video = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision='auto', playstyles=['video']))
            self.assertEqual(video['precision'], 'w4a8')
            self.assertEqual(video['model_ids'], core + video_tail)
            self.assertEqual(started[-1][0], core + video_tail)
            relay = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision='int8', playstyles=['upscale_relayvsr']))
            self.assertEqual(relay['precision'], 'int8')
            self.assertEqual(relay['model_ids'], ['relayvsr_x2_dit', 'relayvsr_x2_vae'])
            self.assertEqual(started[-1][0], ['relayvsr_x2_dit', 'relayvsr_x2_vae'])
            for prec in ('w4a8', 'int8'):
                res = studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision=prec, playstyles=['video']))
                self.assertEqual(res['precision'], prec)
                self.assertEqual(res['model_ids'], core + video_tail)
            for advertised, prec in (('w4a8', 'int8'), ('int8', 'w4a8')):
                doc['capabilities'] = {'inpaint': True, 'dit_quant': [advertised]}
                res = studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision=prec, playstyles=['upscale_relayvsr']))
                self.assertEqual(res['precision'], prec)
                self.assertEqual(res['model_ids'], ['relayvsr_x2_dit', 'relayvsr_x2_vae'])
            doc['capabilities'] = {'inpaint': True, 'dit_quant': []}
            doc['recommended_precision'] = 'int8'
            auto_int8 = studio.api_download_bundle(studio.DownloadBundleReq(
                path=tmp, precision='auto', playstyles=['upscale_relayvsr']))
            self.assertEqual(auto_int8['precision'], 'int8')
            doc['recommended_precision'] = 'auto'
            with self.assertRaises(studio.HTTPException) as ctx:
                studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision='int4', playstyles=['video']))
            self.assertEqual(ctx.exception.status_code, 400)
            with self.assertRaises(studio.HTTPException) as ctx_nv:
                studio.api_download_bundle(studio.DownloadBundleReq(
                    path=tmp, precision='nvfp4', playstyles=['upscale_relayvsr']))
            self.assertEqual(ctx_nv.exception.status_code, 400)

            # No-source local ROCm image weights still require local association.
            installed = {'catalog': [
                {'id': mid, 'installed': True}
                for mid in core + ['dit_ref2va_int4', 'lora_pika_ref2va_6step']
            ]}
            with patch.object(studio, 'scan_models_directory', return_value=installed):
                with self.assertRaises(studio.HTTPException) as ctx_local:
                    studio.api_download_bundle(studio.DownloadBundleReq(
                        path=tmp, precision='w4a8', playstyles=['swap', 'image']))
            self.assertEqual(ctx_local.exception.status_code, 400)
            self.assertIn('请关联本地 ROCm H3 Image 底座目录', str(ctx_local.exception.detail))
            with self.assertRaises(studio.HTTPException):
                studio.api_download_models(studio.DownloadReq(model_ids=['dit_image_w4a8']))

            # Inference gating still follows capabilities.dit_quant.
            self.assertEqual(studio._rocm_image_formats({'dit_quant': []}), [])
            self.assertEqual(studio._rocm_image_dits(
                {'available_dit': [
                    {'role': 'image', 'precision': 'w4a8', 'compatible': True},
                    {'role': 'image', 'precision': 'int8', 'compatible': True},
                ]}, {'dit_quant': []}), [])
            scan_inf = dict(self.scan)
            scan_inf['catalog'] = []
            studio._rocm_image_status(scan_inf, {'image': True, 'dit_quant': []})
            self.assertFalse(scan_inf['ready_for_image'])

    def test_rocm_bundle_keeps_local_image_association_and_rejects_local_only_queue(self):
        doc = dict(self.doc, backend='rocm', recommended_precision='w4a8',
                   capabilities={'inpaint': True, 'dit_quant': ['w4a8', 'int8']})
        installed_core = {'catalog': [
            {'id': mid, 'installed': True}
            for mid in ('qwen3vl_int8', 'video_vae_int8', 'audio_vae_fp32', 'image_vae_2d')
        ]}
        started = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, 'load_config', return_value={'models_dir': tmp, 'model_download_source': 'auto'}), \
             patch.object(studio, 'save_config'), \
             patch.object(studio, 'set_persistent_env_models') as set_env, \
             patch.object(studio, 'run_tela_doctor', return_value=doc), \
             patch.object(studio, 'scan_models_directory', return_value=installed_core), \
             patch.object(studio.TASKS, 'start_task', side_effect=lambda *a: started.append(a)):
            with self.assertRaises(studio.HTTPException) as ctx:
                studio.api_download_bundle(studio.DownloadBundleReq(path=tmp, precision='w4a8', playstyles=['image']))
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertIn('请关联本地 ROCm H3 Image 底座目录', str(ctx.exception.detail))
            set_env.assert_not_called()
            self.assertEqual(started, [])

    def test_http_download_endpoints_accept_rocm_bundle_and_single_requests(self):
        from fastapi.testclient import TestClient
        doc = dict(self.doc, backend='rocm', recommended_precision='w4a8',
                   capabilities={'inpaint': True, 'dit_quant': ['w4a8', 'int8']})
        scan = {'catalog': [
            {'id': 'qwen3vl_int8', 'installed': True},
            {'id': 'video_vae_int8', 'installed': True},
            {'id': 'audio_vae_fp32', 'installed': True},
            {'id': 'image_vae_2d', 'installed': True},
            {'id': 'dit_image_w4a8', 'installed': False},
            {'id': 'dit_ref2va_int4', 'installed': False},
            {'id': 'lora_pika_ref2va_6step', 'installed': False},
        ]}
        started = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {'models_dir': tmp, 'model_download_source': 'auto'}
            client = TestClient(studio.app)
            with patch.object(studio, 'load_config', return_value=cfg), \
                 patch.object(studio, 'save_config'), \
                 patch.object(studio, 'set_persistent_env_models'), \
                 patch.object(studio, 'run_tela_doctor', return_value=doc), \
                 patch.object(studio, 'scan_models_directory', return_value=scan), \
                 patch.object(studio.TASKS, 'start_task', side_effect=lambda kind, title, fn, *args: started.append(args)):
                r = client.post('/api/download-bundle', json={
                    'path': tmp, 'precision': 'w4a8', 'playstyles': ['swap', 'image'],
                    'download_source': 'huggingface'})
                self.assertEqual(r.status_code, 200, r.text)
                bundle = r.json()
                self.assertEqual(bundle['model_ids'], ['dit_ref2va_int4', 'lora_pika_ref2va_6step'])
                self.assertEqual(bundle['local_model_ids'], ['dit_image_w4a8'])
                self.assertEqual(bundle['download_source'], 'huggingface')
                self.assertEqual(started[-1][3], 'huggingface')

                r2 = client.post('/api/download-models', json={
                    'model_ids': ['relayvsr_x2_dit', 'relayvsr_x2_dit'], 'download_source': 'modelscope'})
                self.assertEqual(r2.status_code, 200, r2.text)
                self.assertEqual(r2.json()['download_source'], 'modelscope')
                self.assertEqual(started[-1][0], ['relayvsr_x2_dit'])
                self.assertEqual(started[-1][3], 'modelscope')

    def test_no_cuda_install_or_model_overwrite_on_rocm(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, '_tela_binary_is_rocm', return_value=True), \
             patch.object(studio, '_worker_fix_cublas') as cuda, patch.object(studio, '_worker_fix_ffmpeg') as ffmpeg, \
             patch.object(studio, '_ensure_download_sdks'), patch.object(studio, 'TASKS', studio.TaskManager()):
            root = Path(tmp)
            model = root / 'text_encoders' / 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors'
            model.parent.mkdir()
            model.write_bytes(b'existing file')
            with self.assertRaisesRegex(RuntimeError, '保留现有文件'):
                studio._worker_download_models(['qwen3vl_int8'], root)
            self.assertEqual(model.read_bytes(), b'existing file')
            staged = root / 'staged'
            staged.write_bytes(b'new file')
            with self.assertRaises(FileExistsError):
                studio._publish_download(staged, model, rocm=True)
            self.assertEqual(model.read_bytes(), b'existing file')
            self.assertEqual(staged.read_bytes(), b'new file')
            studio._publish_download(staged, root / 'new-model', rocm=True)
            self.assertEqual((root / 'new-model').read_bytes(), b'new file')
            ffmpeg.assert_not_called()
            studio._worker_fix_all_env()
            cuda.assert_not_called()

    def test_rocm_worker_dedupes_and_skips_valid_existing_files_without_cuda(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(studio, '_tela_binary_is_rocm', return_value=True), \
             patch.object(studio, '_ensure_download_sdks') as sdks, \
             patch.object(studio, '_worker_fix_cublas') as cuda, \
             patch.object(studio, '_worker_fix_ffmpeg') as ffmpeg, \
             patch.object(studio, '_is_valid_downloaded_model', return_value=True) as valid, \
             patch.object(studio, 'TASKS', studio.TaskManager()):
            root = Path(tmp)
            tasks = studio.TASKS
            res = studio._worker_download_models(
                ['qwen3vl_int8', 'qwen3vl_int8'], root, download_source='hf_mirror')
            self.assertEqual(res['download_source'], 'hf_mirror')
            self.assertEqual(res['completed'], ['qwen3vl_32b_minimax_h3_int8_convrot.safetensors'])
            snap = tasks.download_snapshot()
            self.assertEqual(len(snap), 1)
            self.assertEqual(snap[0]['id'], 'qwen3vl_int8')
            self.assertEqual(snap[0]['state'], 'installed')
            self.assertEqual(valid.call_count, 1)
            sdks.assert_called_once_with('hf_mirror')
            cuda.assert_not_called()
            ffmpeg.assert_not_called()

    def test_unsupported_workflows_do_not_reach_the_queue(self):
        for kind in ('video', 'swap', 'upscale'):
            plan = studio._preview_render_plan(studio.PreviewCmdReq(task=kind, params={}), {}, self.doc)
            self.assertFalse(plan['readiness']['ready'])
            self.assertEqual(plan['conflicts'][0]['id'], 'rocm_workflow_missing')
            with self.assertRaises(studio.HTTPException):
                studio._enqueue_render_batch(kind, studio.VideoGenReq(), {}, self.doc, source='mcp')

    def test_hip_ordinals_survive_status_without_nvidia(self):
        gpu0 = {'device': 0, 'arch': 'gfx1100', 'name': 'Radeon A', 'vram_total_mb': 16384}
        gpu1 = {'device': 1, 'arch': 'gfx1100', 'name': 'Radeon B', 'vram_total_mb': 16384, 'vram_free_mb': 12288}
        payload = {'backend': 'rocm', 'gpu': gpu1, 'gpus': [gpu0, gpu1], 'capabilities': self.doc['capabilities']}
        self.assertEqual(studio._rocm_devices({'gpu': gpu1})[0]['index'], 1)
        with patch.dict(studio._DOCTOR_CACHE), patch.dict(studio._GPU_LIVE_CACHE, clear=True), \
             patch.object(studio, '_tela_binary_is_rocm', return_value=True), \
             patch.object(studio, '_probe_tela_doctor_json', return_value=(payload, '')), \
             patch.object(studio, 'enumerate_nvidia_gpus', side_effect=AssertionError('NVIDIA enumeration')), \
             patch.object(studio, 'inspect_nvidia_driver', side_effect=AssertionError('NVIDIA driver')), \
             patch.object(studio, 'load_config', return_value={'gpu_device': 1}), \
             patch.object(studio, 'scan_models_directory', return_value=self.scan), \
             patch.object(studio, 'get_tela_version', return_value='0.1.0-rocm'), \
             patch.object(studio, 'compute_tela_capabilities', return_value={}):
            env = studio.api_status()['env']
            self.assertEqual(env['doctor']['gpu_count'], 2)
            self.assertEqual(env['driver']['gpu_count'], 2)
            self.assertEqual(env['active_gpu_device'], 1)
            self.assertEqual(env['gpus'][1]['name'], 'Radeon B')
            self.assertEqual(env['gpus'][1]['vram_free_gb'], 12.0)
            self.assertIsNone(env['gpus'][0]['vram_free_gb'])
            self.assertEqual(studio._device_cli_flags(env['doctor'], {}), ['--device', '1'])
            self.assertEqual(studio._gpu_live(1)['name'], 'Radeon B')
