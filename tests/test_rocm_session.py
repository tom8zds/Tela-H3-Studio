"""Exercise actual pipes and subprocess cleanup without loading any model."""
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from studio import app, rocm_session


# Only a transport fixture. The generation path always invokes tela.exe.
CHILD = r'''
import json,sys,time
for n,line in enumerate(sys.stdin.buffer):
    request=json.loads(line)
    args=request['args']
    if 'crash' in args: sys.exit(3)
    if 'wait' in args: time.sleep(20)
    print('Step 1/6')
    reply={'id': request['id'], 'ok': True, 'stats': {'reused':n>0,'args':args}}
    if 'wrong' in args: reply['id']='wrong'
    if 'reject' in args: reply.update(ok=False,error='invalid mask')
    print('TELA_STUDIO_V1 '+json.dumps(reply),flush=True)
'''


class ResidentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = rocm_session.ImageSession()
        self.addCleanup(self.session.shutdown)
        self.manager = app.TaskManager()
        self.manager.log = Mock()
        self.parser = Mock()
        launch = subprocess.Popen

        def child(cmd, **kwargs):
            self.assertEqual(cmd, [sys.executable, '--studio-session'])
            return launch([sys.executable, '-u', '-c', CHILD], **kwargs)

        patcher = patch.object(rocm_session.subprocess, 'Popen', side_effect=child)
        self.launch = patcher.start()
        self.addCleanup(patcher.stop)

    def render(self, prompt='中文\n提示词', env=None):
        return self.session.render(self.manager, [sys.executable, 'render', '--prompt', prompt, '-o', '图.png'],
                                   self.root, env or {}, self.parser)

    def test_protocol_gate(self):
        doc = {'backend': 'rocm', 'capabilities': {'studio_session': 1}}
        self.assertTrue(rocm_session.enabled({}, doc))
        self.assertFalse(rocm_session.enabled({'rocm_resident': False}, doc))
        self.assertFalse(rocm_session.enabled({}, {'backend': 'rocm'}))
        self.assertFalse(rocm_session.enabled({}, dict(doc, backend='cuda')))

    def test_reuse_release_and_environment_change(self):
        first = self.render()
        self.assertEqual(first['args'][1], '中文\n提示词')
        self.assertFalse(first['reused'])
        second = self.render('next')
        self.assertEqual(first['pid'], second['pid'])
        self.assertTrue(second['reused'])
        self.assertEqual(self.parser.flush.call_count, 2)
        self.assertIn('Step 1/6', self.parser.feed.call_args.args[0])
        self.assertIsNone(self.manager.proc)
        self.assertFalse(self.render(env={'TELA_MODELS': 'other'})['reused'])
        self.assertEqual(self.launch.call_count, 2)
        with patch.object(app, 'IMAGE_SESSION', self.session):
            self.assertTrue(app.api_rocm_session()['running'])
            self.assertFalse(app.api_rocm_free()['running'])
        self.assertFalse(self.render()['reused'])

    def test_bad_reply_is_never_replayed(self):
        for cmd in ('reject', 'wrong', 'crash'):
            with self.subTest(cmd=cmd), self.assertRaises(RuntimeError):
                self.render(cmd)
            self.assertFalse(self.session.status()['running'])
        self.assertEqual(self.launch.call_count, 3)
        self.assertFalse(self.render()['reused'])

    def test_idle_expiry(self):
        self.session.idle_seconds = 0.1
        self.render()
        for _ in range(100):
            if not self.session.status()['running']:
                break
            time.sleep(0.02)
        self.assertFalse(self.session.status()['running'])

    def test_cancel_closes_only_our_worker(self):
        errors = []
        def job():
            try:
                self.render('wait')
            except RuntimeError as exc:
                errors.append(exc)
        thread = threading.Thread(target=job, daemon=True)
        thread.start()
        for _ in range(100):
            if self.manager.proc is not None:
                break
            time.sleep(0.02)
        self.assertTrue(self.session.status()['busy'])
        with patch.object(app, 'IMAGE_SESSION', self.session), self.assertRaises(app.HTTPException) as refusal:
            app.api_rocm_free()
        self.assertEqual(refusal.exception.status_code, 409)
        self.manager.cancel()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors)
        self.assertFalse(self.session.status()['running'])
        self.manager.cancel_flag = False
        self.assertFalse(self.render()['reused'])
