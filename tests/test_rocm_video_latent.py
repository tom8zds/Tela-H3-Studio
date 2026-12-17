"""Offline tests for ROCm H3 latent upscaler integration (`--latent-upscaler`)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio


class RocmVideoLatentUpscalerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='rocm latent unit-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models_dir = self.root / 'models with space'
        self.tok_dir = self.models_dir / 'text_encoders' / 'qwen25_tokenizer'
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / 'vocab.json').write_text('{}', encoding='utf-8')
        (self.tok_dir / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
        self.cfg = {
            'models_dir': str(self.models_dir),
            'text_quant': 'auto',
            'comfyui_fallback': False,
        }
        self.doc = {
            'backend': 'rocm', 'hip_device_ok': True, 'gpu_count': 1, 'gpu_device': 0,
            'gpu_arch': 'gfx1100', 'vram_total_gb': 16, 'tela_version': '0.5.3-rocm',
            'tela_caps': {'rocm_ck_sol_tiled': True},
            'capabilities': {
                'video': True, 'text_to_video': True, 'video_audio': True,
                'image_to_video': True, 'video_keyframes': True,
                'reference_to_video': True, 'video_reference_files': True,
                'video_attention': ['bf16', 'bf16-wmma', 'ck-int8-tiled', 'ck-sol-tiled'],
                'video_step_cache': ['off', 'tea', 'taylor'],
                'video_czx15': True, 'video_czx15_fast': True,
                'video_lightx2v_fl2va_8step': True, 'video_lightx_fast': True,
                'video_pika_ref2va_6step': True, 'video_pika_fast': True,
                'video_inpaint': True, 'video_inpaint_device_validated': False,
                'video_inpaint_mask_formats': ['png', 'jpg', 'jpeg', 'webp', 'video'],
                'video_inpaint_diff_diffusion': ['auto', 'off'],
                'video_inpaint_audio': ['auto', 'canvas', 'forced', 'generate', 'none'],
                'latent_upscaler': True,
                'latent_upscaler_device_validated': False,
                'latent_upscaler_modes': ['split', 'refine', 'upscale_only'],
                'latent_upscaler_weights': ['f16', 'bf16', 'f32'],
                'latent_upscaler_models': [
                    'h3_upscaler_lms_v0.1',
                    'minimax_h3_latent_upscaler_3d_conv_v1_bf16',
                ],
                'latent_upscaler_folder': 'latent_upscale_models',
            },
        }
        self.lms_path = self.models_dir / 'latent_upscale_models' / 'nested lms dir' / 'h3 lms upscaler v0.1.safetensors'
        self.three_d_path = self.models_dir / 'latent_upscale_models' / '3d conv upscaler v1.safetensors'
        self.scan = {
            'available_dit': [
                {'filename': 'minimax-h3-fl2va-int4.safetensors', 'role': 'fl2va',
                 'precision': 'int4', 'rocm_video_int4': True,
                 'abs_path': str(self.models_dir / 'diffusion_models' / 'fl2va model.safetensors')},
                {'filename': 'minimax-h3-ref2va-int4.safetensors', 'role': 'ref2va',
                 'precision': 'int4', 'rocm_video_int4': True,
                 'abs_path': str(self.models_dir / 'diffusion_models' / 'ref2va model.safetensors')},
            ],
            'available_text_encoders': [
                {'filename': 'qwen.txt', 'precision': 'w4a8'},
                {'filename': 'qwen3vl_int8.safetensors', 'precision': 'int8',
                 'abs_path': str(self.models_dir / 'text_encoders' / 'qwen int8.safetensors')},
            ],
            'catalog': [
                {'id': 'video_vae_int8', 'installed': True,
                 'abs_path': str(self.models_dir / 'vae' / 'video vae.safetensors')},
                {'id': 'audio_vae_fp32', 'installed': True,
                 'abs_path': str(self.models_dir / 'vae' / 'audio vae.safetensors')},
            ],
            'available_loras': [
                {'filename': 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors',
                 'role': 'fl2va', 'size_gb': 2.0},
                {'filename': 'pika_h3_flex_ref2va_v1_bf16.safetensors',
                 'role': 'ref2va', 'size_gb': 2.0},
            ],
            'available_latent_upscalers': [
                {'filename': 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors',
                 'abs_path': str(self.three_d_path), 'size_gb': 0.6,
                 'variant': '3d_conv_v1', 'precision': 'BF16'},
                {'filename': 'nested lms dir/h3 lms upscaler v0.1.safetensors',
                 'abs_path': str(self.lms_path), 'size_gb': 0.6,
                 'variant': 'lms_v01', 'precision': 'BF16'},
            ],
            'qwen_tokenizer_dir': str(self.tok_dir),
        }
        self.probe_output = {
            'probed': True, 'width': 512, 'height': 512, 'fps': 24.0,
            'duration': 1.0, 'nb_frames': 24, 'has_audio': True,
        }

    def plan(self, doc=None, scan=None, **kwargs):
        data = {
            'prompt': '一只猫', 'aspect': 'custom', 'size': '256x256', 'seconds': 1,
            'seed': 12345, 'video_submode': 'standard', 'audio_mode': 'generate',
            'steps': 25, 'shift': '6/3', 'cfg': 1.0, 'lora': 'none',
            'latent_upscaler': 'off',
        }
        data.update(kwargs)
        with patch.object(studio, 'scan_models_directory', return_value=scan or self.scan), \
             patch.object(studio, 'find_tool', side_effect=lambda name: f'/tools with space/{name}'):
            return studio.compile_video_plan(
                studio.VideoGenReq(**data), self.cfg, doc or self.doc, is_preview=True)

    def preview(self, doc=None, scan=None, **kwargs):
        params = {
            'prompt': '一只猫', 'aspect': 'custom', 'size': '256x256', 'seconds': 1,
            'seed': 12345, 'video_submode': 'standard', 'audio_mode': 'generate',
            'steps': 25, 'shift': '6/3', 'cfg': 1.0, 'lora': 'none',
            'latent_upscaler': 'off',
        }
        params.update(kwargs)
        with patch.object(studio, 'scan_models_directory', return_value=scan or self.scan), \
             patch.object(studio, 'find_tool', side_effect=lambda name: f'/tools with space/{name}'):
            return studio._preview_render_plan(
                studio.PreviewCmdReq(task='video', params=params), self.cfg, doc or self.doc)

    def _latent_spec(self, plan):
        cmd = plan['cmd']
        self.assertIn('--latent-upscaler', cmd)
        idx = cmd.index('--latent-upscaler')
        self.assertEqual(len([k for k in cmd if k == '--latent-upscaler']), 1)
        return cmd[idx + 1]

    def test_default_off_keeps_existing_command_and_effective_fields(self):
        base = self.plan()
        self.assertTrue(base['ok'], base['conflicts'])
        self.assertNotIn('--latent-upscaler', base['cmd'])
        self.assertEqual(base['effective']['latent_upscaler'], '')
        self.assertEqual(base['effective']['latent_upscaler_scale'], 1.0)
        self.assertFalse(base['effective']['latent_upscaler_device_validated'])
        self.assertEqual(base['latent_upscaler_meta']['scale'], 1.0)
        self.assertFalse(any('latent' in c['id'] for c in base['conflicts']))
        for off in ('off', 'none', ''):
            p = self.plan(latent_upscaler=off)
            self.assertTrue(p['ok'], p['conflicts'])
            self.assertNotIn('--latent-upscaler', p['cmd'])

    def test_split_auto_steps_aliases_and_paths_with_spaces(self):
        p = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split')
        self.assertTrue(p['ok'], p['conflicts'])
        spec = self._latent_spec(p)
        self.assertEqual(spec, 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:17+8')
        models_arg = p['cmd'][p['cmd'].index('--models') + 1]
        self.assertEqual(models_arg, str(self.models_dir))
        self.assertIn(' ', models_arg)
        ckpt_arg = p['cmd'][p['cmd'].index('--checkpoint') + 1]
        self.assertIn(' ', ckpt_arg)
        self.assertEqual(p['effective']['latent_upscaler'], spec)
        self.assertEqual(p['effective']['latent_upscaler_scale'], 2.0)
        self.assertFalse(p['effective']['latent_upscaler_device_validated'])
        self.assertEqual(p['latent_upscaler_meta']['mode'], 'split')
        self.assertEqual(p['latent_upscaler_meta']['s1'], 17)
        self.assertEqual(p['latent_upscaler_meta']['s2'], 8)
        self.assertEqual(p['latent_upscaler_meta']['scale'], 2.0)
        summary = p['vram_plan']['summary']
        self.assertIn('潜空间二采', summary)
        self.assertIn('未实机验证', summary)

        # LMS alias resolves the nested absolute path, kept as one argv token.
        lms = self.plan(latent_upscaler='lms_v01', latent_upscaler_mode='split')
        self.assertTrue(lms['ok'], lms['conflicts'])
        lms_spec = self._latent_spec(lms)
        self.assertEqual(lms_spec, f'{self.lms_path}:17+8')
        self.assertIn(' ', lms_spec)

        # Direct relative filename resolves the same nested record.
        lms_direct = self.plan(
            latent_upscaler='nested lms dir/h3 lms upscaler v0.1.safetensors',
            latent_upscaler_mode='split')
        self.assertTrue(lms_direct['ok'], lms_direct['conflicts'])
        self.assertEqual(self._latent_spec(lms_direct), f'{self.lms_path}:17+8')

        # Device-validated engines drop the unvalidated warning from the summary.
        doc = copy.deepcopy(self.doc)
        doc['capabilities']['latent_upscaler_device_validated'] = True
        valid = self.plan(doc=doc, latent_upscaler='3d_conv_v1')
        self.assertTrue(valid['ok'], valid['conflicts'])
        self.assertTrue(valid['effective']['latent_upscaler_device_validated'])
        self.assertNotIn('未实机验证', valid['vram_plan']['summary'])

    def test_split_explicit_steps_sigma_and_auto_split_by_route(self):
        explicit = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                             latent_upscaler_s1=10, latent_upscaler_s2=15,
                             latent_upscaler_split_sigma=0.42)
        self.assertTrue(explicit['ok'], explicit['conflicts'])
        self.assertTrue(self._latent_spec(explicit).endswith(':10+15:split=0.42'))
        self.assertEqual(explicit['latent_upscaler_meta']['s1'], 10)
        self.assertEqual(explicit['latent_upscaler_meta']['s2'], 15)

        # One blank side is derived from total steps and stays consistent.
        derived = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                            latent_upscaler_s1=7)
        self.assertTrue(derived['ok'], derived['conflicts'])
        self.assertTrue(self._latent_spec(derived).endswith(':7+18'))
        mismatch = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                             latent_upscaler_s1=10, latent_upscaler_s2=10)
        self.assertFalse(mismatch['ok'])
        self.assertIn('latent_upscaler_split_steps_mismatch',
                      [c['id'] for c in mismatch['conflicts']])
        self.assertEqual(mismatch['cmd'], [])
        # Out-of-range single side must not emit an engine-rejected spec.
        overflow = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                             latent_upscaler_s1=30)
        self.assertFalse(overflow['ok'])
        self.assertIn('latent_upscaler_split_steps_mismatch',
                      [c['id'] for c in overflow['conflicts']])
        self.assertEqual(overflow['cmd'], [])

        # Engine bounds: split sigma must stay below full[s1-1] (0.7612 for 17+8).
        high_sigma = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                               latent_upscaler_split_sigma=0.99)
        self.assertFalse(high_sigma['ok'])
        self.assertIn('latent_upscaler_invalid_split_sigma',
                      [c['id'] for c in high_sigma['conflicts']])
        self.assertEqual(high_sigma['cmd'], [])
        for bad_sigma in (0, -0.1, 1.0, 1.5):
            p = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
                          latent_upscaler_split_sigma=bad_sigma)
            self.assertFalse(p['ok'], bad_sigma)
            self.assertIn('latent_upscaler_invalid_split_sigma',
                          [c['id'] for c in p['conflicts']])
            self.assertEqual(p['cmd'], [])

        # Auto-split presets align with the LightX2V 8-step and CZX 15-step routes.
        lightx = self.plan(
            lora='minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors',
            steps=8, shift='6/3', latent_upscaler='3d_conv_v1', latent_upscaler_mode='split')
        self.assertTrue(lightx['ok'], lightx['conflicts'])
        self.assertTrue(self._latent_spec(lightx).endswith(':6+2'))
        czx = self.plan(
            rocm_video_preset='czx15', steps=15, shift='12/3', cfg=1.0,
            latent_upscaler='3d_conv_v1', latent_upscaler_mode='split')
        self.assertTrue(czx['ok'], czx['conflicts'])
        self.assertTrue(self._latent_spec(czx).endswith(':10+5'))
        czx_bad = self.plan(
            rocm_video_preset='czx15', steps=15, shift='12/3', cfg=1.0,
            latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
            latent_upscaler_s1=2, latent_upscaler_s2=1)
        self.assertFalse(czx_bad['ok'])
        self.assertIn('latent_upscaler_split_steps_mismatch',
                      [c['id'] for c in czx_bad['conflicts']])
        self.assertEqual(czx_bad['cmd'], [])
        # CZX sigma upper bound is full[9] = 0.545.
        czx_sigma = self.plan(
            rocm_video_preset='czx15', steps=15, shift='12/3', cfg=1.0,
            latent_upscaler='3d_conv_v1', latent_upscaler_mode='split',
            latent_upscaler_split_sigma=0.7)
        self.assertFalse(czx_sigma['ok'])
        self.assertIn('latent_upscaler_invalid_split_sigma',
                      [c['id'] for c in czx_sigma['conflicts']])
        self.assertEqual(czx_sigma['cmd'], [])

    def test_refine_upscale_only_size_scale_and_invalid_values(self):
        refine = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                           latent_upscaler_denoise=0.45)
        self.assertTrue(refine['ok'], refine['conflicts'])
        self.assertTrue(self._latent_spec(refine).endswith(':denoise=0.45'))
        self.assertEqual(refine['latent_upscaler_meta']['mode'], 'refine')
        self.assertEqual(refine['latent_upscaler_meta']['refine_base_steps'], 25)
        self.assertEqual(refine['latent_upscaler_meta']['refine_stage2_steps'], 12)

        size = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                         latent_upscaler_size='1920x1088')
        self.assertTrue(size['ok'], size['conflicts'])
        self.assertTrue(self._latent_spec(size).endswith(':denoise=0.45:size=1920x1088'))
        self.assertEqual(size['latent_upscaler_meta']['size'], '1920x1088')
        scaled = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                           latent_upscaler_scale=1.5)
        self.assertTrue(scaled['ok'], scaled['conflicts'])
        self.assertTrue(self._latent_spec(scaled).endswith(':denoise=0.45:x1.5'))
        self.assertEqual(scaled['effective']['latent_upscaler_scale'], 1.5)

        only = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='upscale_only')
        self.assertTrue(only['ok'], only['conflicts'])
        self.assertEqual(self._latent_spec(only),
                         'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors')
        self.assertEqual(only['latent_upscaler_meta']['mode'], 'upscale_only')
        only_size = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='upscale_only',
                              latent_upscaler_size='640x384')
        self.assertTrue(only_size['ok'], only_size['conflicts'])
        self.assertTrue(self._latent_spec(only_size).endswith(':size=640x384'))
        only_scale = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='upscale_only',
                               latent_upscaler_scale=1.5)
        self.assertTrue(only_scale['ok'], only_scale['conflicts'])
        self.assertTrue(self._latent_spec(only_scale).endswith(':x1.5'))

        # Legacy "denoise" mode alias maps to refine.
        alias = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='denoise')
        self.assertTrue(alias['ok'], alias['conflicts'])
        self.assertEqual(alias['latent_upscaler_meta']['mode'], 'refine')

        for bad_dn in (0, -0.2, 1.2):
            p = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                          latent_upscaler_denoise=bad_dn)
            self.assertFalse(p['ok'], bad_dn)
            self.assertIn('latent_upscaler_invalid_denoise', [c['id'] for c in p['conflicts']])
            self.assertEqual(p['cmd'], [])
        bad_size = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                             latent_upscaler_size='1920x1080')
        self.assertFalse(bad_size['ok'])
        self.assertIn('latent_upscaler_invalid_size', [c['id'] for c in bad_size['conflicts']])
        self.assertEqual(bad_size['cmd'], [])
        for bad_scale in (0.5, 5.0):
            p = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='upscale_only',
                          latent_upscaler_scale=bad_scale)
            self.assertFalse(p['ok'], bad_scale)
            self.assertIn('latent_upscaler_invalid_scale', [c['id'] for c in p['conflicts']])
            self.assertEqual(p['cmd'], [])
        # Engine spatial bounds: side length must be at least 64 and at most 4096.
        tiny = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                         latent_upscaler_size='32x64')
        self.assertFalse(tiny['ok'])
        self.assertIn('latent_upscaler_invalid_size', [c['id'] for c in tiny['conflicts']])
        self.assertEqual(tiny['cmd'], [])
        huge = self.plan(latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine',
                         aspect='custom', size='2560x2560', latent_upscaler_scale=2.0)
        self.assertFalse(huge['ok'])
        self.assertIn('latent_upscaler_invalid_size', [c['id'] for c in huge['conflicts']])
        self.assertEqual(huge['cmd'], [])

    def test_mutexes_pika_lcm_step_cache_and_rocm_post_options(self):
        pika = self.plan(
            video_submode='multiref', ref_items=['ref.png'], lora='auto_pika',
            steps=6, shift='12/3', cfg=1.0,
            latent_upscaler='3d_conv_v1', latent_upscaler_mode='refine')
        self.assertFalse(pika['ok'])
        self.assertIn('rocm_video_latent_upscaler_lcm', [c['id'] for c in pika['conflicts']])
        msg = ' '.join(c['message'] for c in pika['conflicts'] if c['id'] == 'rocm_video_latent_upscaler_lcm')
        self.assertIn('LCM', msg)
        self.assertEqual(pika['cmd'], [])
        self.assertFalse(studio._plan_readiness(pika, 'video')['ready'])

        for cache in ('tea', 'taylor'):
            p = self.plan(latent_upscaler='3d_conv_v1', step_cache=cache)
            self.assertFalse(p['ok'], cache)
            self.assertIn('rocm_video_latent_upscaler_step_cache',
                          [c['id'] for c in p['conflicts']])
            self.assertEqual(p['cmd'], [])
            self.assertFalse(studio._plan_readiness(p, 'video')['ready'])

        pixel = self.plan(latent_upscaler='3d_conv_v1', upscaler='relayvsr')
        self.assertFalse(pixel['ok'])
        ids = [c['id'] for c in pixel['conflicts']]
        self.assertIn('rocm_video_post', ids)
        self.assertIn('rocm_video_latent_upscaler_post_mutex', ids)
        self.assertEqual(pixel['cmd'], [])

        color = self.plan(latent_upscaler='3d_conv_v1', color_match='reinhard')
        self.assertFalse(color['ok'])
        ids = [c['id'] for c in color['conflicts']]
        self.assertIn('rocm_video_post', ids)
        self.assertIn('rocm_video_latent_upscaler_post_mutex', ids)
        self.assertEqual(color['cmd'], [])

        # Latent stays mutually exclusive with other ROCm video submodes.
        extend = self.plan(video_submode='extend', extend_clip='clip.mp4',
                           latent_upscaler='3d_conv_v1')
        self.assertFalse(extend['ok'])
        self.assertIn('rocm_video_extend_post_mutex', [c['id'] for c in extend['conflicts']])
        self.assertEqual(extend['cmd'], [])
        inpaint = self.plan(video_submode='inpaint', canvas_path='canvas.mp4',
                            mask_path='mask.png', latent_upscaler='3d_conv_v1')
        self.assertFalse(inpaint['ok'])
        self.assertIn('rocm_inpaint_post', [c['id'] for c in inpaint['conflicts']])
        self.assertEqual(inpaint['cmd'], [])

    def test_old_engine_capability_and_mode_gating(self):
        old_doc = copy.deepcopy(self.doc)
        old_doc['capabilities'].pop('latent_upscaler', None)
        p = self.plan(doc=old_doc, latent_upscaler='3d_conv_v1')
        self.assertFalse(p['ok'])
        cap = next(c for c in p['conflicts'] if c['id'] == 'rocm_video_latent_upscaler_capability')
        self.assertIn('capabilities.latent_upscaler', cap['message'])
        self.assertEqual(cap['fix_patch'], {'latent_upscaler': 'off'})
        self.assertEqual(p['cmd'], [])
        self.assertEqual(p['effective']['latent_upscaler'], '')
        self.assertFalse(studio._plan_readiness(p, 'video')['ready'])
        preview = self.preview(doc=old_doc, latent_upscaler='3d_conv_v1')
        self.assertFalse(preview['readiness']['ready'])
        self.assertTrue(any('latent_upscaler' in r for r in preview['readiness']['reasons']))
        # Default off still compiles on the old engine.
        plain = self.plan(doc=old_doc)
        self.assertTrue(plain['ok'], plain['conflicts'])
        self.assertNotIn('--latent-upscaler', plain['cmd'])

        false_doc = copy.deepcopy(self.doc)
        false_doc['capabilities']['latent_upscaler'] = False
        p_false = self.plan(doc=false_doc, latent_upscaler='3d_conv_v1')
        self.assertIn('rocm_video_latent_upscaler_capability',
                      [c['id'] for c in p_false['conflicts']])
        self.assertEqual(p_false['cmd'], [])

        restricted = copy.deepcopy(self.doc)
        restricted['capabilities']['latent_upscaler_modes'] = ['refine', 'upscale_only']
        split = self.plan(doc=restricted, latent_upscaler='3d_conv_v1',
                          latent_upscaler_mode='split')
        self.assertFalse(split['ok'])
        mode_conf = next(c for c in split['conflicts']
                         if c['id'] == 'rocm_video_latent_upscaler_mode')
        self.assertIn('split', mode_conf['message'])
        self.assertIn('refine', mode_conf['message'])
        self.assertEqual(split['cmd'], [])
        refine = self.plan(doc=restricted, latent_upscaler='3d_conv_v1',
                           latent_upscaler_mode='refine')
        self.assertTrue(refine['ok'], refine['conflicts'])
        self.assertEqual(refine['latent_upscaler_meta']['mode'], 'refine')

        no_modes = copy.deepcopy(self.doc)
        no_modes['capabilities']['latent_upscaler_modes'] = []
        p_no_modes = self.plan(doc=no_modes, latent_upscaler='3d_conv_v1')
        self.assertFalse(p_no_modes['ok'])
        cap2 = next(c for c in p_no_modes['conflicts']
                    if c['id'] == 'rocm_video_latent_upscaler_capability')
        self.assertIn('latent_upscaler_modes', cap2['message'])
        self.assertEqual(p_no_modes['cmd'], [])

    def test_missing_model_conflicts_are_readable_and_block_commands(self):
        scan = copy.deepcopy(self.scan)
        scan['available_latent_upscalers'] = []
        lms = self.plan(scan=scan, latent_upscaler='lms_v01')
        self.assertFalse(lms['ok'])
        conf = next(c for c in lms['conflicts'] if c['id'] == 'latent_upscaler_ckpt_missing')
        self.assertIn('LMS v0.1', conf['message'])
        self.assertIn('models/latent_upscale_models/', conf['message'])
        self.assertEqual(lms['cmd'], [])
        self.assertEqual(lms['effective']['latent_upscaler'], '')
        self.assertFalse(studio._plan_readiness(lms, 'video')['ready'])
        preview = self.preview(scan=scan, latent_upscaler='lms_v01')
        self.assertFalse(preview['readiness']['ready'])
        self.assertTrue(any('latent_upscale_models' in r for r in preview['readiness']['reasons']))

        three = self.plan(scan=scan, latent_upscaler='3d_conv_v1')
        self.assertFalse(three['ok'])
        msg = next(c['message'] for c in three['conflicts']
                   if c['id'] == 'latent_upscaler_ckpt_missing')
        self.assertIn('3D-Conv v1', msg)
        self.assertEqual(three['cmd'], [])

        only_lms = copy.deepcopy(self.scan)
        only_lms['available_latent_upscalers'] = [
            u for u in only_lms['available_latent_upscalers'] if u.get('variant') == 'lms_v01']
        p3 = self.plan(scan=only_lms, latent_upscaler='3d_conv_v1')
        self.assertFalse(p3['ok'])
        self.assertIn('latent_upscaler_ckpt_missing', [c['id'] for c in p3['conflicts']])
        # Default off still works without any latent model installed.
        plain = self.plan(scan=scan)
        self.assertTrue(plain['ok'], plain['conflicts'])
        self.assertNotIn('--latent-upscaler', plain['cmd'])

    def test_status_capability_and_model_readiness(self):
        st = copy.deepcopy(self.scan)
        studio._rocm_image_status(st, self.doc['capabilities'], gpu_arch='gfx1100')
        self.assertTrue(st['rocm_latent_upscaler_supported'])
        self.assertEqual(st['rocm_latent_upscaler_modes'], ['split', 'refine', 'upscale_only'])
        self.assertTrue(st['rocm_latent_upscaler_ready'])
        self.assertTrue(st['ready_for_latent_upscaler'])

        st_empty = copy.deepcopy(self.scan)
        st_empty['available_latent_upscalers'] = []
        studio._rocm_image_status(st_empty, self.doc['capabilities'], gpu_arch='gfx1100')
        self.assertTrue(st_empty['rocm_latent_upscaler_supported'])
        self.assertFalse(st_empty['rocm_latent_upscaler_ready'])
        self.assertFalse(st_empty['ready_for_latent_upscaler'])

        caps_old = copy.deepcopy(self.doc['capabilities'])
        caps_old.pop('latent_upscaler', None)
        st_old = copy.deepcopy(self.scan)
        studio._rocm_image_status(st_old, caps_old, gpu_arch='gfx1100')
        self.assertFalse(st_old['rocm_latent_upscaler_supported'])
        self.assertEqual(st_old['rocm_latent_upscaler_modes'], [])
        self.assertFalse(st_old['rocm_latent_upscaler_ready'])
        self.assertFalse(st_old['ready_for_latent_upscaler'])

        caps_restr = copy.deepcopy(self.doc['capabilities'])
        caps_restr['latent_upscaler_modes'] = ['refine']
        st_restr = copy.deepcopy(self.scan)
        studio._rocm_image_status(st_restr, caps_restr, gpu_arch='gfx1100')
        self.assertTrue(st_restr['rocm_latent_upscaler_supported'])
        self.assertEqual(st_restr['rocm_latent_upscaler_modes'], ['refine'])
        self.assertTrue(st_restr['rocm_latent_upscaler_ready'])

        caps_no_modes = copy.deepcopy(self.doc['capabilities'])
        caps_no_modes['latent_upscaler_modes'] = []
        st_no_modes = copy.deepcopy(self.scan)
        studio._rocm_image_status(st_no_modes, caps_no_modes, gpu_arch='gfx1100')
        self.assertFalse(st_no_modes['rocm_latent_upscaler_supported'])
        self.assertFalse(st_no_modes['ready_for_latent_upscaler'])

    def test_standard_worker_entry_argv_and_meta_with_spaces(self):
        req = studio.VideoGenReq(
            prompt='一只猫', aspect='custom', size='256x256', seconds=1, seed=12345,
            latent_upscaler='lms_v01', latent_upscaler_mode='split', lora='none',
            steps=25, shift='6/3', cfg=1.0)
        captured = {}

        def fake_render(cmd, *, env, capture_tela_hud, video_profile):
            captured['cmd'] = list(cmd)
            captured['env'] = dict(env)
            Path(cmd[cmd.index('-o') + 1]).write_bytes(b'fake latent mp4')
            return 0

        with tempfile.TemporaryDirectory(prefix='rocm latent out-') as out_root, \
             patch.object(studio, 'OUTPUT_DIR', Path(out_root)), \
             patch.object(studio, '_safe_tela_io_dir', return_value=Path(out_root)), \
             patch.object(studio, '_refresh_doc_if_queued_stale', return_value=self.doc), \
             patch.object(studio, 'scan_models_directory', return_value=self.scan), \
             patch.object(studio, 'find_tool', side_effect=lambda name: f'/tools with space/{name}'), \
             patch.object(studio, 'probe_media_file', return_value=dict(self.probe_output)), \
             patch.object(studio.TASKS, 'run_cmd', side_effect=fake_render), \
             patch.object(studio.TASKS, 'log'), \
             patch.object(studio.TASKS, 'last_tela_error', return_value=''), \
             patch.object(studio, '_record_last_run'):
            (Path(out_root) / 'videos').mkdir()
            result = studio._worker_gen_video(req, self.cfg, self.doc)
            cmd = captured['cmd']
            self.assertEqual(len([k for k in cmd if k == '--latent-upscaler']), 1)
            spec = cmd[cmd.index('--latent-upscaler') + 1]
            self.assertEqual(spec, f'{self.lms_path}:17+8')
            self.assertIn(' ', spec)
            self.assertEqual(spec.count(':'), 1)  # absolute path + 17+8, no shell splitting
            self.assertIn(' ', cmd[cmd.index('--models') + 1])
            self.assertEqual(captured['env'].get('TELA_VIDEO_PROFILE'), '1')
            out_path = Path(result['path'])
            meta = json.loads(out_path.with_suffix('.meta.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['latent_upscaler'], f'{self.lms_path}:17+8')
            self.assertEqual(meta['params']['latent_upscaler'], 'lms_v01')
            self.assertEqual(meta['base_size'], '256x256')
            self.assertEqual(meta['size'], '512x512')
            self.assertEqual(result['size'], '512x512')


if __name__ == '__main__':
    unittest.main()
