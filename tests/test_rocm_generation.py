"""Opt-in test for an idle, dedicated local Studio instance with real HIP weights.

Set STUDIO_ROCM_TEST_PORT to its loopback port. All renders go through the
normal Studio queue. Generated PNGs and metadata remain in its gallery.
"""
import hashlib
import io
import os
from pathlib import Path
import time
import unittest
import uuid

import requests
from PIL import Image, ImageChops


@unittest.skipUnless(os.environ.get('STUDIO_ROCM_TEST_PORT'), 'requires a dedicated ROCm Studio instance')
class ResidentGeneration(unittest.TestCase):
    def setUp(self):
        self.base = 'http://127.0.0.1:' + str(int(os.environ['STUDIO_ROCM_TEST_PORT']))
        self.prefix = '常驻回归_' + uuid.uuid4().hex[:10]
        self.http = requests.Session()
        self.http.trust_env = False
        self.addCleanup(self.http.close)
        task = self.api('/api/task')
        self.assertFalse(task['running'] or task['queue']['total_queued'] or task['queue']['paused'])
        self.assertFalse(self.api('/api/rocm/session')['running'], 'use a fresh test instance')
        status = self.api('/api/status')
        self.assertTrue(status['config']['rocm_resident'])
        self.assertEqual(status['env']['doctor']['capabilities']['studio_session'], 1)

    def api(self, path, data=None):
        response = self.http.request('GET' if data is None else 'POST', self.base + path, json=data, timeout=45)
        self.assertEqual(response.status_code, 200, response.text[:500])
        return response.json()

    def render(self, tag, seed=12345, prompt='two cats on a cat tree', **fields):
        params = dict(aspect='custom', size='512x512', steps=6, cfg=1, seed=seed, prompt=prompt,
                      out_name=self.prefix + '_' + tag, keep_raw_prompt=True)
        params.update(fields)
        started = time.monotonic()
        job_id = self.api('/api/generate/image', params)['tasks'][0]['id']
        while time.monotonic() - started < 1200:
            done = self.api('/api/task')['queue'].get('last_completed') or {}
            if done.get('id') == job_id:
                break
            time.sleep(0.25)
        else:
            self.fail('render timed out')
        self.assertEqual(done['status'], 'done', done.get('error'))
        state = self.api('/api/rocm/session')
        self.assertTrue(state['running'] and not state['busy'])
        entry = next(item for item in self.api('/api/gallery?kind=image')['items'] if item['rel'] == done['output_rel'])
        stats = entry['meta']['rocm_session']
        self.assertEqual(stats['pid'], state['pid'])
        self.assertEqual(stats['elapsed_ms'], state['last']['elapsed_ms'])
        self.assertLessEqual(stats['host_resident_bytes'], stats['host_effective_bytes'])
        data = Path(entry['path']).read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual('%dx%d' % image.size, params['size'])
        digest = hashlib.sha256(data).hexdigest()
        print(tag, digest, round(time.monotonic() - started, 3), stats, flush=True)
        return stats, digest, entry['path']

    def test_generation_sequence(self):
        a, original, source = self.render('A')
        b, changed, ref = self.render('B', 12346)
        c, repeated, _ = self.render('A2')
        self.assertNotEqual(original, changed)
        self.assertEqual(original, repeated)
        self.assertFalse(a['reused'])
        for stats in (b, c):
            self.assertTrue(stats['reused'])
            self.assertEqual(stats['pid'], a['pid'])
            self.assertEqual(stats['prompt_hits'], 1)
            self.assertEqual(stats['text_file_read_bytes'], 0)
        pair = dict(prompt='把图一和图二中的猫放在同一张沙发上', ref_images=[source, ref])
        first, _, _ = self.render('pair', **pair)
        second, _, _ = self.render('pair2', 12346, **pair)
        pair['ref_images'].reverse()
        reverse, _, _ = self.render('reverse', **pair)
        self.assertEqual([x['reference_hits'] for x in (first, second, reverse)], [0, 2, 2])
        self.assertEqual([x['edit_condition_hits'] for x in (first, second, reverse)], [0, 1, 0])
        mask = Image.new('L', (512, 512), 0)
        mask.paste(255, (256, 333, 512, 512))
        buf = io.BytesIO()
        mask.save(buf, format='PNG')
        upload = self.http.post(self.base + '/api/upload', files={'file': ('mask.png', buf.getvalue(), 'image/png')}, timeout=30)
        upload.raise_for_status()
        for i in range(2):
            stats, _, path = self.render('paint' + str(i), 12345 + i, 'a green velvet cushion',
                                         image_submode='inpaint', canvas_path=source, mask_path=upload.json()['path'],
                                         mask_grow=0, mask_feather=0, denoise=1)
            self.assertEqual(stats['pid'], a['pid'])
            self.assertEqual(stats['canvas_hits'], i)
            with Image.open(source) as src, Image.open(path) as out:
                diff = ImageChops.difference(src.convert('RGB'), out.convert('RGB'))
            self.assertIsNotNone(diff.getbbox())
            diff.paste((0, 0, 0), mask=mask)
            self.assertIsNone(diff.getbbox())
        self.assertFalse(self.api('/api/rocm/session/free', {})['running'])
        fresh, again, _ = self.render('reload')
        self.assertFalse(fresh['reused'])
        self.assertEqual(original, again)
        self.assertFalse(self.api('/api/rocm/session/free', {})['running'])
