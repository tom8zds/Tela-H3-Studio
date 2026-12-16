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

    def test_image_only_readiness_and_bundle(self):
        caps = self.doc['capabilities']
        self.scan.update(ready_for_video=True, ready_for_swap=True, ready_for_upscale=True, catalog=[])
        studio._rocm_image_status(self.scan, caps)
        self.assertTrue(self.scan['ready_for_image'])
        for task in ('video', 'swap', 'upscale'):
            self.assertFalse(self.scan['ready_for_' + task])
        self.scan['available_text_encoders'].pop()
        studio._rocm_image_status(self.scan, caps)
        self.assertFalse(self.scan['ready_for_image'])
        for prec in ('w4a8', 'int8'):
            ids = studio.build_bundle_model_ids(prec, ['image'], rocm=True)
            self.assertEqual(ids, ['qwen3vl_int8', 'image_vae_2d', 'dit_image_' + prec])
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
