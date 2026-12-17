"""Studio's ROCm video plan must match the narrower native CLI."""
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import app as studio


class RocmVideoTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix='rocm video unit-')
        self.addCleanup(self._tmp.cleanup)
        self.tok_dir = Path(self._tmp.name) / '模型 目录' / 'text_encoders' / 'qwen25_tokenizer'
        self.tok_dir.mkdir(parents=True)
        (self.tok_dir / 'vocab.json').write_text('{}', encoding='utf-8')
        (self.tok_dir / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
        self.doc = dict(backend='rocm', hip_device_ok=True, gpu_count=1, gpu_device=0, vram_total_gb=16,
                        capabilities=dict(video=True, text_to_video=True, video_audio=True))
        self.scan = dict(available_dit=[
            dict(filename='other-int4', role='ref2va', precision='int4'),
            dict(filename='ref2va', role='ref2va', precision='int4', rocm_video_int4=True),
            dict(filename='fl2va', role='fl2va', precision='int4', rocm_video_int4=True, abs_path='extra/视频.safetensors')],
            available_text_encoders=[dict(filename='wrong',precision='w4a8'),dict(filename='int8',precision='int8')],
            catalog=[dict(id='video_vae_int8',installed=True,abs_path='vae/video.safetensors'),
                     dict(id='audio_vae_fp32',installed=True,abs_path='extra/audio.safetensors')],
            qwen_tokenizer_dir=str(self.tok_dir))
        self.cfg = dict(models_dir='models',text_quant='auto',comfyui_fallback=False)

    def plan(self, **kwargs):
        data = dict(prompt='一只猫', aspect='custom', size='256x256', seconds=1,seed=12345)
        with patch.object(studio, 'scan_models_directory',return_value=self.scan), \
             patch.object(studio, 'find_tool',return_value='ffmpeg'):
            return studio.compile_video_plan(studio.VideoGenReq(**(data | kwargs)),self.cfg,self.doc,is_preview=True)

    def test_base_plan(self):
        p = self.plan()
        self.assertTrue(p['ok'],p['conflicts'])
        cmd = p['cmd']
        self.assertIn(' ', cmd[cmd.index('--tokenizer') + 1])
        for flag,value in [('--checkpoint','extra/视频.safetensors'),('--text-encoder','int8'),
                           ('--audio-vae','extra/audio.safetensors'),('--video-vae','vae/video.safetensors'),
                           ('--tokenizer',str(self.tok_dir)),
                           ('--frames','24'),('--seed','12345'),('--shift','6/3'),('--steps','25'),
                           ('--sampler','euler'),('--audio','generate'),('--size','256x256')]:
            self.assertEqual(cmd[cmd.index(flag)+1],value)
        self.assertEqual(p['effective']['padded_frames'],39)
        self.assertFalse(set(cmd) & {'--lora','--spark','--step-cache','--cuda-graph','--window-frames'})
        studio._rocm_image_status(self.scan,self.doc['capabilities'])
        self.assertTrue(self.scan['ready_for_video'])
        self.assertFalse(self.scan['ready_for_image'])

    def test_missing_tokenizer_blocks_with_readable_conflict_and_empty_cmd(self):
        scan = dict(self.scan)
        scan.pop('qwen_tokenizer_dir')
        empty_models = Path(self._tmp.name) / 'empty models 目录'
        empty_models.mkdir()
        cfg = dict(self.cfg, models_dir=str(empty_models))
        data = dict(prompt='一只猫', aspect='custom', size='256x256', seconds=1, seed=12345)
        with patch.dict(os.environ, {'TELA_TOKENIZER': ''}, clear=False), \
             patch.object(studio, 'scan_models_directory', return_value=scan), \
             patch.object(studio, 'find_tool', return_value='ffmpeg'):
            p = studio.compile_video_plan(studio.VideoGenReq(**data), cfg, self.doc, is_preview=True)
        self.assertFalse(p['ok'])
        self.assertEqual(p['cmd'], [])
        self.assertEqual(p['cmd_display'], '')
        self.assertIn('rocm_video_tokenizer', [c['id'] for c in p['conflicts']])
        msg = ' '.join(c['message'] for c in p['conflicts'])
        self.assertIn('models/text_encoders/qwen25_tokenizer', msg)
        self.assertIn('TELA_TOKENIZER', msg)

    def test_tokenizer_resolves_from_models_root_with_spaces(self):
        scan = dict(self.scan)
        scan.pop('qwen_tokenizer_dir')
        models = Path(self._tmp.name) / 'models root 目录'
        tok = models / 'text_encoders' / 'qwen25_tokenizer'
        tok.mkdir(parents=True)
        (tok / 'vocab.json').write_text('{}', encoding='utf-8')
        (tok / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')
        cfg = dict(self.cfg, models_dir=str(models))
        data = dict(prompt='一只猫', aspect='custom', size='256x256', seconds=1, seed=12345)
        with patch.dict(os.environ, {'TELA_TOKENIZER': ''}, clear=False), \
             patch.object(studio, 'scan_models_directory', return_value=scan), \
             patch.object(studio, 'find_tool', return_value='ffmpeg'):
            p = studio.compile_video_plan(studio.VideoGenReq(**data), cfg, self.doc, is_preview=True)
        self.assertTrue(p['ok'], p['conflicts'])
        self.assertEqual(p['cmd'][p['cmd'].index('--tokenizer') + 1], str(tok))
        self.assertIn(' ', p['cmd'][p['cmd'].index('--tokenizer') + 1])

    def test_tea_requires_capability_and_sends_studio_threshold(self):
        self.assertFalse(self.plan(step_cache='tea')['ok'])
        self.doc['capabilities']['video_step_cache'] = ['off', 'tea']
        for checkpoint, threshold in [('ref2va', None), ('fl2va', 0.12)]:
            plan = self.plan(checkpoint=checkpoint, step_cache='tea', step_cache_thresh=threshold)
            self.assertTrue(plan['ok'], plan['conflicts'])
            cmd = plan['cmd']
            self.assertNotIn('--lora', cmd)
            self.assertEqual(cmd[cmd.index('--step-cache')+1], 'tea')
            self.assertEqual(cmd[cmd.index('--step-cache-thresh')+1], str(threshold or 0.15))
            self.assertEqual(plan['effective']['steps'], 25)
        for bad in [0, -1, float('nan'), float('inf'), 1e-88, 1e60]:
            self.assertFalse(self.plan(step_cache='tea', step_cache_thresh=bad)['ok'])
        self.assertFalse(self.plan(step_cache_thresh=0.15)['ok'])
        self.assertFalse(self.plan(step_cache='reuse')['ok'])

    def test_taylor_only_for_supported_base_and_valid_alpha(self):
        self.assertFalse(self.plan(step_cache='taylor')['ok'])
        self.doc['capabilities']['video_step_cache'] = ['off','tea','taylor']
        for alpha in (None, -1, 0, 0.5, 2):
            p = self.plan(step_cache='taylor',step_cache_alpha=alpha)
            self.assertTrue(p['ok'],p['conflicts'])
            self.assertEqual(p['effective']['steps'],25)
            self.assertEqual(p['effective']['step_cache'],'taylor')
            self.assertEqual(p['cmd'][p['cmd'].index('--step-cache')+1],'taylor')
            self.assertEqual(float(p['cmd'][p['cmd'].index('--step-cache-alpha')+1]),-0.15 if alpha is None else alpha)
        for mode,alpha in [('off',0),('tea',-0.15),('taylor',-1.01),('taylor',2.01),('taylor',float('nan'))]:
            self.assertFalse(self.plan(step_cache=mode,step_cache_alpha=alpha)['ok'])
        self.assertFalse(self.plan(step_cache='taylor',step_cache_thresh=0)['ok'])

    def test_video_route_is_complete_and_legacy_sol_stays_distinct(self):
        name='minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        self.scan['available_loras']=[dict(filename=name, role='fl2va')]
        self.doc.update(gpu_arch='gfx1100',tela_caps={'rocm_ck_sol_tiled':True})
        caps=self.doc['capabilities']
        caps.update(video_lightx2v_fl2va_8step=True,video_step_cache=['off','tea','taylor'],
                    video_attention=['bf16','bf16-wmma','ck-sol-tiled'],video_keyframes=True)
        fast=dict(rocm_video_preset='lightx-fast',lora=name)
        czx=dict(rocm_video_preset='czx15')
        self.assertFalse(self.plan(**fast)['ok'])
        self.assertFalse(self.plan(**czx)['ok'])
        caps.update(video_lightx_fast=True,video_czx15=True)
        p=self.plan(**fast)
        self.assertTrue(p['ok'],p['conflicts'])
        self.assertEqual(p['cmd'][p['cmd'].index('--video-preset')+1],'lightx-fast')
        self.assertEqual(studio._rocm_video_env(p['effective']),{})
        self.assertEqual(p['effective']['steps'],8)
        self.assertIn('attn=ck-sol-tiled',p['cmd'])
        self.assertNotIn('--video-preset',self.plan(lora=name,rocm_lightx_sol=True)['cmd'])
        for extra in [dict(rocm_lightx_sol=True),dict(rocm_vae_ck=True),dict(lora='none'),dict(step_cache='tea'),dict(steps=15),dict(attn_quant='bf16')]:
            self.assertFalse(self.plan(**(fast|extra))['ok'],extra)
        for extra in [{},dict(video_submode='fl2va',first_frame='a.png')]:
            p=self.plan(**czx,**extra)
            self.assertTrue(p['ok'],p['conflicts'])
            self.assertEqual(p['effective']['steps'],15)
            self.assertEqual(p['effective']['shift'],'12/3')
            self.assertEqual(p['cmd'][p['cmd'].index('--knots')+1],studio.CZX_15STEP_KNOTS)
            self.assertNotIn('--lora',p['cmd']); self.assertNotIn('--steps',p['cmd'])
        for extra in [dict(steps=8),dict(shift='6/3'),dict(checkpoint='ref2va'),dict(lora=name),dict(step_cache='taylor'),dict(knots='1,0')]:
            self.assertFalse(self.plan(**czx,**extra)['ok'],extra)
        self.assertFalse(self.plan(rocm_video_preset='unknown')['ok'])
        self.assertNotIn('--video-preset',self.plan()['cmd'])

    def test_staged_fast_recipes_require_matching_model_and_capabilities(self):
        name = 'pika_h3_flex_ref2va_v1_bf16.safetensors'
        light = 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        self.scan['available_loras'] = [dict(filename=name,role='ref2va'),dict(filename=light,role='fl2va')]
        self.doc.update(gpu_arch='gfx1100')
        caps = self.doc['capabilities']
        caps.update(video_pika_ref2va_6step=True,video_czx15=True,video_lightx2v_fl2va_8step=True,
                    video_attention=['ck-sol-tiled','ck-int8-tiled'], video_keyframes=True,
                    video_step_cache=['off','tea','taylor'],reference_to_video=True)
        czx = dict(rocm_video_preset='czx15-fast')
        pika = dict(rocm_video_preset='pika-fast', video_submode='multiref', ref_items=['a.png'], lora='auto_pika')
        for req, flag, knots, steps, role in [(czx,'video_czx15_fast',studio.CZX_15STEP_KNOTS,15,'fl2va'),
                                               (pika,'video_pika_fast',studio.PIKA_6STEP_KNOTS,6,'ref2va')]:
            self.assertFalse(self.plan(**req)['ok'])
            caps[flag] = True
            for opts in [req,req|dict(knots=knots),req|dict(steps=steps)]:
                plan = self.plan(**opts)
                self.assertTrue(plan['ok'],plan['conflicts'])
                cmd = plan['cmd']
                self.assertEqual(plan['effective']['ckpt_role'],role)
                self.assertEqual(plan['effective']['steps'],steps)
                for key, value in [('--video-preset',req['rocm_video_preset']),('--sampler','lcm' if steps==6 else 'euler'),
                                   ('--cfg','1'),('--shift','12/3'),('--knots',knots),('--quant','attn=ck-sol-tiled')]:
                    self.assertEqual(cmd[cmd.index(key)+1],value)
                self.assertFalse({'--steps','--step-cache','--spark'} & set(cmd))
                self.assertEqual('--lora' in cmd,steps==6)
                self.assertEqual(studio._rocm_video_env(plan['effective']),{})
            for bad in [dict(attn_quant='bf16'),dict(step_cache='tea'),dict(step_cache='taylor'),dict(steps=8),
                        dict(lora=light),dict(rocm_lightx_sol=True),dict(rocm_vae_ck=True),dict(shift='6/3')]:
                self.assertFalse(self.plan(**(req|bad))['ok'],bad)
            with patch.dict(caps,video_attention=['ck-sol-tiled']):
                self.assertFalse(self.plan(**req)['ok'])
            with patch.dict(self.doc,gpu_arch='gfx1030'):
                self.assertFalse(self.plan(**req)['ok'])
        self.assertTrue(self.plan(**czx,video_submode='fl2va',last_frame='a.png')['ok'])
        for bad in [dict(lora='none'),dict(ref_items=[]),dict(rocm_video_preset='lightx-fast')]:
            self.assertFalse(self.plan(**(pika|bad))['ok'])
        self.scan['available_loras'].pop(0)
        self.assertFalse(self.plan(**pika)['ok'])

    def test_vae_and_wmma_are_independent_and_opt_in(self):
        name='minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        self.scan['available_loras']=[dict(filename=name, role='fl2va')]
        self.doc.update(gpu_arch='gfx1100',tela_caps={'rocm_ck_sol_tiled':True})
        caps=self.doc['capabilities']
        caps.update(video_lightx2v_fl2va_8step=True,video_step_cache=['off','tea','taylor'])
        self.assertFalse(self.plan(rocm_vae_ck=True)['ok'])
        self.assertFalse(self.plan(lora=name,rocm_lora_wmma=True)['ok'])
        caps.update(video_vae_attention=['original','ck-int8'],video_lora_gemm=['ordered','vector128','wmma-bf16'],
                    video_attention=['bf16','bf16-wmma','ck-int8-tiled','ck-sol-tiled'])
        self.assertFalse(self.plan(rocm_lora_wmma=True)['ok'])
        self.assertFalse(self.plan(lora=name,step_cache='taylor')['ok'])
        for attention in ('ck-int8-tiled','ck-sol-tiled'):
            p=self.plan(attn_quant=attention,rocm_vae_ck=True,step_cache='taylor')
            self.assertTrue(p['ok'],p['conflicts'])
            self.assertIn('attn='+attention,p['cmd'])
            self.assertEqual(studio._rocm_video_env(p['effective']),{'TELA_VIDEO_VAE_ATTN':'ck-int8'})
        for sol in (False,True):
            for wmma in (False,True):
                for vae in (False,True):
                    p=self.plan(lora=name,rocm_lightx_sol=sol,rocm_lora_wmma=wmma,rocm_vae_ck=vae)
                    self.assertTrue(p['ok'],p['conflicts'])
                    env=studio._rocm_video_env(p['effective'])
                    self.assertEqual(env.get('TELA_VIDEO_LORA_GEMM'), 'wmma-bf16' if wmma else 'vector128' if sol else None)
                    self.assertEqual(env.get('TELA_VIDEO_VAE_ATTN'),'ck-int8' if vae else None)
                    self.assertEqual('attn=ck-sol-tiled' in p['cmd'],sol)
                    self.assertEqual('WMMA BF16' in p['vram_plan']['summary'],wmma)
        self.assertEqual(studio._rocm_video_env(self.plan()['effective']),{})
        self.assertEqual(studio._ROCM_LIGHTX_SOL_ENV['TELA_VIDEO_LORA_GEMM'],'vector128')
        self.doc['gpu_arch']='gfx1030'
        for opts in [dict(rocm_vae_ck=True),dict(rocm_lora_wmma=True,lora=name),dict(attn_quant='ck-int8-tiled')]:
            self.assertFalse(self.plan(**opts)['ok'])

    def test_lightx2v_installed_names_and_fixed_recipe(self):
        a = 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        b = 'nested/' + a.replace('_comfyui', '_768p_comfyui')
        wrong = 'minimax_h3_fl2v_turbo_8step_v2.0_comfyui_bf16.safetensors'
        self.scan['available_loras'] = [dict(filename=name, role='fl2va', abs_path='D:/模型/'+name) for name in (wrong, b, a)]
        self.assertFalse(self.plan(lora='auto_lightx2v')['ok'])
        self.doc['capabilities'].update(video_lightx2v_fl2va_8step=True, video_step_cache=['off', 'tea'],
                                        video_keyframes=True, reference_to_video=True, video_max_reference_images=9)
        studio._rocm_image_status(self.scan, self.doc['capabilities'])
        self.assertEqual(self.scan['rocm_lightx2v'], [a,b])
        self.assertNotIn('--lora', self.plan()['cmd'])
        for requested, expected in [('auto_lightx2v',a),(b,b),('D:/模型/'+a,a)]:
            p = self.plan(lora=requested, lora_strength=0.75, video_submode='fl2va', last_frame='b.png')
            self.assertTrue(p['ok'],p['conflicts'])
            cmd = p['cmd']
            self.assertEqual(cmd[cmd.index('--lora')+1], 'D:/模型/'+expected+':0.75:branch')
            self.assertEqual(cmd[cmd.index('--steps')+1], '8')
            self.assertNotIn('--step-cache',cmd)
            self.assertEqual(p['effective']['lora'],expected)
            self.assertEqual(p['effective']['ckpt_role'],'fl2va')
        self.assertFalse(self.plan(lora=wrong)['ok'])
        for bad in [dict(checkpoint='ref2va'),dict(steps=25),dict(shift='bad'),dict(shift='12/3'),
                    dict(cfg=2,prompt_neg='fog'),dict(step_cache='tea'),dict(lora_mode='fold'),
                    dict(video_submode='multiref',ref_items=['a.png']),dict(lora2=b),dict(lora_strength=0),
                    dict(lora_strength=1e-100),dict(lora_strength=3),dict(lora_strength=float('nan'))]:
            with self.subTest(**bad):
                self.assertTrue(self.plan(lora=a,expert_override=True,**bad)['has_hard_errors'])
        self.scan['available_loras'] = self.scan['available_loras'][:1]
        self.assertFalse(self.plan(lora='auto_lightx2v')['ok'])

    def test_lightx_sol_recipe_is_explicit_and_device_scoped(self):
        name = 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        self.scan['available_loras'] = [dict(filename=name, role='fl2va')]
        self.doc['capabilities'].update(video_lightx2v_fl2va_8step=True,video_attention=['bf16','bf16-wmma'])
        flags = dict(lora=name,rocm_lightx_sol=True,seconds=5,size='1312x736')
        self.assertFalse(self.plan(**flags)['ok'])
        self.doc.update(gpu_arch='gfx1100',tela_caps={'rocm_ck_sol_tiled':True})
        p = self.plan(**flags)
        self.assertTrue(p['ok'],p['conflicts'])
        self.assertTrue(p['effective']['rocm_lightx_sol'])
        self.assertEqual(p['effective']['attn_quant'],'ck-sol-tiled')
        self.assertIn('attn=ck-sol-tiled',p['cmd'])
        self.assertIn('4096',p['vram_plan']['summary'])
        self.assertEqual(studio._ROCM_LIGHTX_SOL_ENV['TELA_VIDEO_LORA_GEMM'],'vector128')
        self.assertEqual(studio._ROCM_LIGHTX_SOL_ENV['TELA_VIDEO_ROPE'],'wave')
        self.assertNotIn('TELA_VIDEO_GEMM',studio._tela_runtime_env(self.cfg))
        self.assertFalse(self.plan(rocm_lightx_sol=True)['ok'])
        self.assertFalse(self.plan(**flags,attn_quant='bf16')['ok'])
        self.assertFalse(self.plan(lora=name,attn_quant='ck-sol-tiled')['ok'])
        self.assertNotIn('attn=ck-sol-tiled',self.plan(lora=name)['cmd'])
        self.doc['gpu_arch']='gfx1030'
        self.assertFalse(self.plan(**flags)['ok'])

    def test_pika_ref2va_uses_baked_six_step_lcm_only(self):
        file = 'nested/pika_h3_flex_ref2va_v1_bf16.safetensors'
        hd = 'pika_h3_flex_turbo_8step_hd_ref2va.safetensors'
        self.scan['available_loras'] = [dict(filename=f,role='ref2va',abs_path='D:/模型/'+f) for f in [hd,file]]
        self.doc['capabilities'].update(reference_to_video=True, video_step_cache=['off','tea'],
                                        video_reference_files=True,video_lightx2v_fl2va_8step=True)
        data = dict(video_submode='multiref', ref_items=['a.png','guide.mp4'], lora='auto_pika')
        self.assertFalse(self.plan(**data)['ok'])
        self.doc['capabilities']['video_pika_ref2va_6step'] = True
        studio._rocm_image_status(self.scan,self.doc['capabilities'])
        self.assertEqual(self.scan['rocm_pika'], [file])
        for override in [{},dict(lora=file,steps=6,sampler='lcm'),dict(knots=studio.PIKA_6STEP_KNOTS)]:
            plan = self.plan(**(data|override))
            self.assertTrue(plan['ok'],plan['conflicts'])
            cmd = plan['cmd']
            for flag,want in [('--sampler','lcm'),('--shift','12/3'),('--knots',studio.PIKA_6STEP_KNOTS),
                              ('--checkpoint','ref2va'),('--lora','D:/模型/'+file+':1:branch')]:
                self.assertEqual(cmd[cmd.index(flag)+1],want)
            self.assertFalse(set(cmd) & {'--steps','--step-cache','--spark'})
            self.assertEqual(plan['effective']['steps'],6)
            self.assertIn('LCM 6',plan['vram_plan']['summary'])
        for bad in [dict(lora=hd),dict(steps=8),dict(shift='6/3'),dict(shift='bad'),dict(sampler='euler'),
                    dict(ref_items=[]),dict(checkpoint='fl2va'),dict(knots='1,0.2,0'),dict(lora_mode='fold'),
                    dict(step_cache='tea'),dict(lora_strength=0),dict(cfg=2,prompt_neg='fog'),
                    dict(video_submode='standard',ref_items=[]),dict(lora='none',sampler='lcm')]:
            with self.subTest(**bad):
                self.assertTrue(self.plan(**(data|bad))['has_hard_errors'])
        self.scan['available_loras'].pop()
        self.assertFalse(self.plan(**data)['ok'])

    def test_attention_default_and_explicit_override(self):
        self.assertFalse(self.plan(attn_quant='bf16-wmma')['ok'])
        self.assertNotIn('--quant',self.plan(attn_quant='bf16')['cmd'])
        self.doc['capabilities'].update(video_attention=['bf16','bf16-wmma'],video_attention_default='bf16-wmma')
        auto = self.plan()
        self.assertEqual(auto['effective']['attn_quant'],'bf16-wmma')
        self.assertNotIn('--quant',auto['cmd'])
        for mode in ['bf16','bf16-wmma']:
            plan = self.plan(attn_quant=mode)
            self.assertTrue(plan['ok'],plan['conflicts'])
            self.assertEqual(plan['effective']['attn_quant'],mode)
            cmd = plan['cmd']
            self.assertEqual(cmd[cmd.index('--quant')+1],f'attn={mode}')
        self.assertFalse(self.plan(attn_quant='fp8')['ok'])

    def test_silent_needs_no_audio_model(self):
        self.scan['catalog'].pop()
        self.assertFalse(self.plan()['ok'])
        p = self.plan(audio_mode='none',checkpoint='ref2va',cfg=2,prompt_neg='blur',seconds=1.625)
        self.assertTrue(p['ok'],p['conflicts'])
        self.assertEqual(p['effective']['frames'],39)
        self.assertIn('--prompt-neg',p['cmd'])
        self.assertNotIn('--audio-vae',p['cmd'])

    def test_unsupported_options_and_legacy_build(self):
        for changes in [dict(ref_image='x'),dict(video_submode='shots'),dict(last_frame='y'),dict(lora='pika'),
                        dict(dit_quant='int8'),dict(extra_args='--spark on'),dict(step_cache='tea'),
                        dict(cfg=2),dict(shift='bad'),dict(text_encoder='wrong'),dict(checkpoint='other-int4'),
                        dict(seconds=0),dict(sampler='lcm'),dict(audio_mode='forced'),dict(upscaler='relayvsr')]:
            with self.subTest(**changes):
                p=self.plan(expert_override=True,**changes)
                self.assertTrue(p['has_hard_errors'])
                with self.assertRaises(RuntimeError):
                    studio._raise_if_plan_blocked(p)
        self.doc['capabilities']['video']=False
        self.assertFalse(self.plan()['ok'])

    def test_conditioned_plans_route_models_and_preserve_order(self):
        self.doc['capabilities'].update(image_to_video=True, video_keyframes=True, reference_to_video=True,
                                        video_max_reference_images=9)
        cases = [
            (dict(ref_image='开场.png'), 'I2VA', 'fl2va', ['--first-frame', '开场.png']),
            (dict(video_submode='fl2va', last_frame='end.png'), 'L2VA', 'fl2va', ['--last-frame', 'end.png']),
            (dict(video_submode='fl2va', first_frame='begin.png', last_frame='end.png'), 'FL2VA', 'fl2va',
                ['--first-frame', 'begin.png', '--last-frame', 'end.png']),
            (dict(video_submode='multiref', ref_items=['b.png', 'a.jpg:0.28mp']), 'Ref2VA', 'ref2va',
                ['--ref','b.png:match','--ref','a.jpg:0.28mp']),
        ]
        for args, workflow, role, expected in cases:
            with self.subTest(workflow=workflow):
                p=self.plan(**args)
                self.assertTrue(p['ok'],p['conflicts'])
                self.assertEqual(p['effective']['rocm_workflow'],workflow)
                self.assertEqual(p['effective']['ckpt_role'],role)
                pos=p['cmd'].index(expected[0])
                self.assertEqual(p['cmd'][pos:pos+len(expected)],expected)
                self.assertEqual(p['effective']['visual_inputs'],len(expected)//2)
                self.assertEqual(p['effective']['video_submode'],args.get('video_submode','standard'))
                self.assertFalse(self.plan(**args, checkpoint='ref2va' if role=='fl2va' else 'fl2va')['ok'])

    def test_conditioned_workflows_never_silently_fall_back(self):
        self.doc['capabilities'].update(image_to_video=True,video_keyframes=True,reference_to_video=True)
        for args in [dict(video_submode='fl2va'), dict(video_submode='multiref'),
                     dict(ref_image='x.mp4'),dict(ref_image='a.png',first_frame='x.png'),
                     dict(video_submode='multiref',ref_items=['a.png']*10),
                     dict(video_submode='fl2va',last_frame='a.png',ref_items=['b.png'])]:
            self.assertFalse(self.plan(**args)['ok'],args)
        for invalid in ['v.mp4','a.wav','a.jpg:prompt','a.png:max','a.png:w0','a.png:0mp','a.png:0x128','a.png:match:0.5mp']:
            self.assertFalse(self.plan(video_submode='multiref',ref_items=[invalid])['ok'],invalid)
        self.scan['available_dit']=[self.scan['available_dit'][-1]]
        self.assertFalse(self.plan(video_submode='multiref',ref_items=['ref.png'])['ok'])

    def test_visual_video_reference_gating_and_size_only_payload(self):
        self.doc['capabilities'].update(reference_to_video=True, video_reference_files=True)
        p=self.plan(video_submode='multiref',ref_items=['guide.mp4','blue.png'])
        self.assertTrue(p['ok'],p['conflicts'])
        self.assertEqual(p['effective']['reference_videos'],1)
        self.assertIn('--ffprobe',p['cmd'])
        self.assertEqual([p['cmd'][i+1] for i,k in enumerate(p['cmd']) if k=='--ref'],['guide.mp4:0.23mp','blue.png:match'])
        self.assertFalse(self.plan(video_submode='multiref',ref_items=['a.mp4','b.mp4'])['ok'])
        self.assertFalse(self.plan(video_submode='multiref',ref_items=['guide.mp4'],audio_mode='forced')['ok'])
        self.assertEqual(studio._rocm_output_size(studio.VideoGenReq(size='256x256')), '256x256')
        self.assertEqual(self.plan(aspect='16:9',mp='0.98',size='256x256')['effective']['size'],'256x256')
        self.assertFalse(self.plan(aspect='16:9',mp='0.98',size='bad')['ok'])
        self.assertEqual(self.plan(aspect='16:9',mp='0.98',size='')['effective']['size'],'1312x736')

    def test_detect_mixed_roots(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'minimax-h3-ref2va-int4.safetensors'
            header={'model.diffusion_model.adaln_t_table':{},'model.diffusion_model.final_layer.audio_out.weight':{}}
            for name in ['q_weight','smooth_scale','w_scale','lora_up','lora_down']:
                header['blocks.0.attn.qkv_proj.'+name]={}
            for expected in [True,False]:
                raw=json.dumps(header).encode()
                p.write_bytes(struct.pack('<Q',len(raw))+raw)
                self.assertEqual(studio.inspect_safetensors_header(p)['rocm_video_int4'],expected)
                header.pop('blocks.0.attn.qkv_proj.smooth_scale',None)

    def test_worker_records_engine_fields_separately_from_requested_options(self):
        name = 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors'
        self.scan['available_loras'] = [dict(filename=name, role='fl2va')]
        self.doc.update(gpu_arch='gfx1100', tela_caps={'rocm_ck_sol_tiled':True})
        self.doc['capabilities'].update(video_lightx2v_fl2va_8step=True, video_attention=['bf16','bf16-wmma'])
        req = studio.VideoGenReq(lora=name, prompt='test', rocm_lightx_sol=True, seed=12345, seconds=5)
        def fake_render(cmd, *, env, capture_tela_hud, video_profile):
            self.assertEqual(env['TELA_VIDEO_PROFILE'], '1')
            self.assertEqual(env['TELA_VIDEO_GPU_EVENTS'], '')
            self.assertEqual(env['TELA_VIDEO_LORA_GEMM'], 'vector128')
            self.assertTrue(capture_tela_hud)
            self.assertIn('attn=ck-sol-tiled', cmd)
            video_profile.update(attention='ck-sol-tiled', vae_ck_int8=False, steps=8)
            Path(cmd[cmd.index('-o')+1]).touch()
            return 0
        with tempfile.TemporaryDirectory() as root, \
             patch.object(studio, 'OUTPUT_DIR', Path(root)), \
             patch.object(studio, '_safe_tela_io_dir', return_value=Path(root)), \
             patch.object(studio, '_refresh_doc_if_queued_stale', return_value=self.doc), \
             patch.object(studio, 'scan_models_directory', return_value=self.scan), \
             patch.object(studio, 'find_tool', return_value='ffmpeg'), \
             patch.object(studio.TASKS, 'run_cmd', side_effect=fake_render), \
             patch.object(studio.TASKS, 'log'), patch.object(studio, '_record_last_run'):
            (Path(root)/'videos').mkdir()
            result = studio._worker_gen_video(req,self.cfg,self.doc)
            meta = json.loads(Path(result['path']).with_suffix('.meta.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['rocm_video_profile'], result['rocm_video_profile'])
            self.assertEqual(meta['rocm_video_profile']['attention'], 'ck-sol-tiled')
            self.assertEqual(meta['params']['attn_quant'], 'auto')
            self.assertNotIn('rocm_video_profile', meta['params'])

    def test_preview_is_capability_gated(self):
        self.assertNotIn('--preview', self.plan()['cmd'])
        self.doc['capabilities']['video_preview'] = True
        cmd = self.plan()['cmd']
        self.assertEqual(cmd[cmd.index('--preview') + 1], 'on')

    def test_preview_mode_maps_to_on_off_without_neural_claims(self):
        # Old/unsupported ROCm engines never receive an unknown --preview flag.
        for mode in ('auto', 'linear', 'taeh3_12', 'taeh3_24', 'off'):
            self.cfg['preview_mode'] = mode
            for caps in ({}, {'video_hud_v1': False}):
                self.doc['capabilities'] = dict(video=True, text_to_video=True, video_audio=True, **caps)
                plan = self.plan()
                self.assertTrue(plan['ok'], plan['conflicts'])
                self.assertNotIn('--preview', plan['cmd'], mode)
                self.assertEqual(plan['effective']['preview'], '')
        # Engines advertising preview keep the existing capability contract; all
        # shared modes map to linear on/off (never taeh3 / :fps= on ROCm).
        for cap_key in ('video_preview', 'video_hud_v1'):
            for mode, expected in [('auto', 'on'), ('linear', 'on'), ('taeh3_12', 'on'),
                                   ('taeh3_24', 'on'), ('off', 'off')]:
                self.doc['capabilities'] = dict(video=True, text_to_video=True, video_audio=True,
                                                **{cap_key: True})
                with self.subTest(cap=cap_key, mode=mode):
                    self.cfg['preview_mode'] = mode
                    p = self.plan()
                    self.assertTrue(p['ok'], p['conflicts'])
                    cmd = p['cmd']
                    self.assertEqual(cmd[cmd.index('--preview') + 1], expected)
                    self.assertEqual(p['effective']['preview'], expected)
                    self.assertFalse(any('taeh3' in str(x).lower() or ':fps=' in str(x) for x in cmd))
                    with patch.object(studio, 'scan_models_directory', return_value=self.scan), \
                         patch.object(studio, 'find_tool', return_value='ffmpeg'):
                        render = studio.compile_video_plan(
                            studio.VideoGenReq(prompt='一只猫', aspect='custom', size='256x256', seconds=1, seed=12345),
                            self.cfg, self.doc, is_preview=False)
                    self.assertEqual(render['cmd'][render['cmd'].index('--preview') + 1], expected)

    def test_video_job_releases_the_image_session_first(self):
        manager = studio.TaskManager()
        events = []
        def render():
            events.append('render')
            return {'kind':'video'}
        with patch.object(studio.IMAGE_SESSION,'release',side_effect=lambda: events.append('free')), \
             patch.object(manager,'_begin_task_runtime'), patch.object(manager,'log'):
            result = manager.run_queued_render({'kind':'video','_fn':render})
        self.assertEqual(result['status'],'done')
        self.assertEqual(events,['free','render'])


class VideoTimingTests(unittest.TestCase):
    def test_profile_is_per_process_and_separates_total_from_steps(self):
        import io
        from unittest.mock import Mock
        p = dict(frames=120, padded_frames=124, steps=8, actual_nfe=8, rows=35337, tile_rows=4096,
                 resident_limit=47, block_hits=376, block_loads=24, attention='ck-sol-tiled',
                 gemm='PanelsQS', adapter_gemm='vector128', video_rope='wave', block_trace=False,
                 vae_ck_int8=False, vae_dpp=True, input_vision_ms=16.98, conditioning_ms=20122.53,
                 preload_ms=16530.686, sampling_excluding_preload_ms=407253.105, step_ms=[50531]*8,
                 audio_decode_ms=3941.43, video_decode_and_mux_ms=135095.844, total_ms=583699.697,
                 prompt='not in history metrics', adapter_file='local/file')
        prefix = 'TELA_VIDEO_PROFILE_V1 '
        p.update(gpu_event_capture=True,vae_tiles=168,vae_batch_capacity=3,vae_batches=56,vae_tiles_ms=80000,
                 sampled_gpu_layers=[dict(step=1,layers=[0,24,49],layer_ms=[25,38,50],base_ms=[10,20,30],lora_ms=[1,2,3],
                                          attention_ms=[12,14,16],prompt='not included')])
        report = {}
        manager = studio.TaskManager()
        with patch.object(studio.subprocess, 'Popen') as popen, patch.object(manager, 'log'), \
             patch.object(studio, 'inject_nvidia_cuda_paths'):
            for line, target in [(prefix + json.dumps(p), report), ('no profile', {})]:
                proc = Mock(stdout=io.BytesIO(('\x1b[?25lStep 8/8\n\x1b[?25h\n' + line + '\r\n').encode()))
                proc.wait.return_value = 0
                popen.return_value = proc
                self.assertEqual(manager.run_cmd(['tela.exe','render'], capture_tela_hud=True, video_profile=target), 0)
                if target is not report:
                    self.assertEqual(target, {})
        self.assertTrue(report['gpu_intervals_nested'])
        self.assertTrue(report['gpu_event_capture'])
        normal = dict(p, gpu_event_capture=False, wmma_local_fence=True)
        normal.pop('sampled_gpu_layers')
        host = studio._rocm_video_profile(prefix + json.dumps(normal))
        self.assertFalse(host['gpu_event_capture'])
        self.assertTrue(host['wmma_local_fence'])
        self.assertNotIn('gpu_intervals_nested', host)
        runtime = dict(normal,slot_policy='early_reuse',free_at_plan_bytes=16180<<20,
                       fast_preset='lightx-fast',dense_warmup_steps=0,accelerated=True,
                       stream_slot=True,resident_limit=41,preloaded=42,block_hits=329,block_loads=71,
                       step_hits=[42]+[41]*7,step_loads=[8]+[9]*7,step_attention=['ck-sol-tiled']*8)
        info = studio._rocm_video_profile(prefix+json.dumps(runtime))
        self.assertEqual(info['free_at_plan_mib'],16180.)
        for key in ['fast_preset','slot_policy','dense_warmup_steps','step_hits','step_loads','step_attention']:
            self.assertEqual(info[key],runtime[key])
        for bad in [dict(step_hits=[41]*8),dict(step_loads=[9]*7),dict(step_hits=[True]*8)]:
            self.assertFalse(studio._rocm_video_profile(prefix+json.dumps(runtime|bad)))
        self.assertNotIn('stream_slot', host)
        for loaded in (42, 1):
            hits = 41 * 7 + loaded
            slotted = dict(normal, accelerated=True, stream_slot=True, resident_limit=41,
                           preloaded=loaded, block_hits=hits, block_loads=400-hits)
            profile = studio._rocm_video_profile(prefix + json.dumps(slotted))
            self.assertTrue(profile['stream_slot'])
            self.assertEqual(profile['preloaded'], loaded)
            self.assertEqual(profile['block_hits'], hits)
            for bad in [dict(preloaded=41), dict(preloaded=True), dict(stream_slot=1),
                        dict(accelerated=False), dict(block_hits=hits-1, block_loads=401-hits)]:
                self.assertEqual(studio._rocm_video_profile(prefix + json.dumps(slotted | bad)), {})
        self.assertEqual(host['step_s'], report['step_s'])
        for change in [dict(layer_ms=None),dict(layer_ms=[10,20,50]),dict(layer_ms=[25000]*3),
                       dict(lora_ms=[14581.9,22936.8,626.8])]:
            bad = dict(p, sampled_gpu_layers=[p['sampled_gpu_layers'][0] | change])
            check = studio._rocm_video_profile(prefix + json.dumps(bad))
            self.assertFalse(check['gpu_intervals_nested'])
            self.assertNotIn('sample_mean_base_ms',check)
            self.assertEqual(check['total_s'],report['total_s'])
        self.assertFalse(any(k.startswith('sample_mean_') for k in report))
        self.assertEqual(report['vae_batches'],56)
        self.assertEqual(report['vae_tiles_s'],80.)
        self.assertNotIn('prompt',report['sampled_gpu_layers'][0])
        self.assertEqual(report['sampling_excluding_preload_s'], 407.253)
        self.assertEqual(report['preload_s'], 16.531)
        self.assertEqual(report['step_s'], [50.531]*8)
        self.assertEqual(report['attention'], 'ck-sol-tiled')
        self.assertFalse(report['vae_ck_int8'])
        self.assertNotIn('prompt', report)
        self.assertNotIn('adapter_file', report)
        for bad in [dict(total_ms=float('nan')), dict(block_trace=True), dict(block_hits=400),
                    dict(attention='bad/path'), dict(frames=-1), dict(steps=False)]:
            self.assertEqual(studio._rocm_video_profile(prefix+json.dumps(p | bad)), {})
        for bad in ('', '[]', '{}', 'null', '{bad'):
            self.assertEqual(studio._rocm_video_profile(prefix+bad), {})
