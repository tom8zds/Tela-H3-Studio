"""Own exactly one local Rust image worker for the serial Studio task queue."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any
import uuid


DEFAULT_IDLE_SECONDS = 300
MARKER = 'TELA_STUDIO_V1 '


def enabled(cfg: dict, doc: dict) -> bool:
    return (doc.get('backend') == 'rocm'
            and (doc.get('capabilities') or {}).get('studio_session') == 1
            and cfg.get('rocm_resident', True))


class ImageSession:
    def __init__(self, idle_seconds: float = DEFAULT_IDLE_SECONDS):
        self.idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._proc = None
        self._key = None
        self._timer = None
        self._busy = False
        self._retire = False
        self._stats = {}
        self._finished = 0.0

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                'running': running, 'busy': self._busy,
                'pid': self._proc.pid if running else None,
                'idle_seconds': self.idle_seconds,
                'expires_in': max(0, round(self.idle_seconds - (time.monotonic() - self._finished)))
                              if running and not self._busy else None,
                'last': dict(self._stats) if running else {},
            }

    def _stop_locked(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        proc = self._proc
        if proc is None:
            return
        self._proc = self._key = None
        self._stats = {}
        # EOF ends the Rust input loop, releasing mappings, HIP allocations
        # and page-locked buffers. Never signal a daemon we did not start.
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()

    def release(self, *, after_task=False) -> bool:
        with self._lock:
            if self._busy:
                if after_task:
                    self._retire = True
                return False
            self._stop_locked()
            return True

    def shutdown(self):
        with self._lock:
            if self._busy:
                self._retire = True
                if self._proc and self._proc.poll() is None:
                    self._proc.terminate()
            else:
                self._stop_locked()

    def _expire(self):
        with self._lock:
            # A cancelled timer may already be waiting on this lock.
            if self._timer is threading.current_thread() and not self._busy:
                self._stop_locked()

    def _begin(self, exe: str, cwd: Path, env: dict[str, str]):
        info = Path(exe).stat()
        key = (exe, info.st_size, info.st_mtime_ns, cwd, sorted(env.items()))
        with self._lock:
            if self._busy:
                raise RuntimeError('ROCm 图像任务正在执行')
            if self._timer:
                self._timer.cancel()
                self._timer = None
            if self._key != key or self._proc is None or self._proc.poll() is not None:
                self._stop_locked()
                child_env = dict(os.environ)
                for name, value in env.items():
                    if value:
                        child_env[name] = value
                    else:
                        child_env.pop(name, None)
                self._proc = subprocess.Popen(
                    [exe, '--studio-session'], cwd=str(cwd), env=child_env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                )
                self._key = key
            self._busy = True
            self._retire = False
            return self._proc

    def render(self, manager, cmd: list[str], cwd: Path, env: dict[str, str], parser) -> dict:
        if cmd[1:2] != ['render']:
            raise ValueError('expected a render command')
        token = uuid.uuid4().hex
        payload = json.dumps({'id': token, 'args': cmd[2:]}, ensure_ascii=False).encode('utf-8') + b'\n'
        proc = self._begin(cmd[0], cwd, env)
        stats = None
        try:
            with manager.lock:
                if manager.cancel_flag:
                    raise RuntimeError('任务已取消')
                manager.proc = proc
            manager.log(f'[ROCm] pid={proc.pid} request={token}')
            proc.stdin.write(payload)
            proc.stdin.flush()
            for raw in proc.stdout:
                line = raw.decode('utf-8', errors='replace')
                if not line.startswith(MARKER):
                    parser.feed(line)
                    continue
                parser.flush()
                reply = json.loads(line[len(MARKER):])
                if reply.get('id') != token:
                    raise RuntimeError('ROCm 会话响应编号不匹配')
                if reply.get('ok') is not True:
                    raise RuntimeError(str(reply.get('error') or 'ROCm 渲染失败'))
                if not isinstance(reply.get('stats'), dict):
                    raise RuntimeError('ROCm 会话缺少统计信息')
                stats = reply['stats']
                manager.log(f'[ROCm] pid={proc.pid} {json.dumps(stats, ensure_ascii=False)}')
                return dict(stats, pid=proc.pid)
            parser.flush()
            raise RuntimeError(f'ROCm 常驻进程已退出 ({proc.poll()})')
        except (ValueError, OSError) as exc:
            raise RuntimeError(f'ROCm 会话通信失败，{exc}') from exc
        finally:
            with manager.lock:
                manager.proc = None
                canceled = manager.cancel_flag
            with self._lock:
                self._busy = False
                if stats is None or canceled or self._retire or proc.poll() is not None:
                    self._stop_locked()
                else:
                    self._stats = stats
                    self._finished = time.monotonic()
                    self._timer = threading.Timer(self.idle_seconds, self._expire)
                    self._timer.daemon = True
                    self._timer.start()
