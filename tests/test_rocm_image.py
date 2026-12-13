"""Test the Studio command compiler without a model, GPU or inference runtime."""
import unittest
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
        del self.doc['capabilities']['inpaint']
        self.assertIn('rocm_canvas_missing', {c['id'] for c in self.plan()['conflicts']})
        self.assertTrue(self.plan(canvas_path='', mask_path='')['ok'])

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
