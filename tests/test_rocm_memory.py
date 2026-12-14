"""Exercise WDDM memory readings without Windows or a GPU."""
import ctypes as ct
import unittest
from unittest.mock import patch

from studio import app, rocm_memory as mem

A = '0000000011111111'
B = 'fedcba9801234567'


class AdapterMemory(unittest.TestCase):
    def test_match_by_luid_not_device_order_or_capacity(self):
        d = {(A, 0): 13 << 30, (B, 0): 5 << 30}
        s = {(B, 0): 64 << 20, (A, 0): 2 << 30}
        self.assertEqual(mem._select(d, s, B.upper(), False), {'mem_used_gb': 5., 'mem_shared_gb': .062})
        self.assertEqual(mem._select(d, s, '', True), {})
        self.assertEqual(mem._select(d, s, '0000000000000001', True), {})
        self.assertEqual(mem._select({**d, (B, 1): 0}, s, B, False), {})
        self.assertEqual(mem._select({(A, 0): 0}, {}, '', True), {'mem_used_gb': 0.})
        self.assertEqual(mem._select({(A, 0): None}, {(A, 0): 0}, '', True), {'mem_shared_gb': 0.})
        self.assertEqual(mem._select({(A, 0): 0}, {}, '', False), {})

    def test_read_large_pdh_array_and_invalid_samples(self):
        # Keep the original strings alive while the fake PDH API copies the array.
        rows = (mem._Item * 4)(
            mem._Item('luid_0x0_0x11111111_phys_0', mem._Value(1, 12 << 30)),
            mem._Item('luid_0xFEDCBA98_0x01234567_phys_0', mem._Value(2, 17)),
            mem._Item('luid_0x0_0x11111111_phys_1', mem._Value(0, -1)),
            mem._Item('_Total', mem._Value(0, 32 << 30)),
        )

        class FakePdh:
            @staticmethod
            def PdhGetFormattedCounterArrayW(h, fmt, size, count, buf):
                size._obj.value = ct.sizeof(rows)
                if buf is None:
                    return mem._MORE_DATA
                count._obj.value = len(rows)
                ct.memmove(buf, rows, ct.sizeof(rows))
                return 0

        self.assertEqual(mem._array(FakePdh(), 1), {(A, 0): 12 << 30, (B, 0): None, (A, 1): None})

    def test_live_cache_is_per_adapter_and_never_uses_doctor_free(self):
        doc = {'backend': 'rocm', 'gpus': app._rocm_devices({'gpus': [
            {'device': i, 'name': 'Radeon', 'adapter_luid': luid, 'vram_total_mb': 16384, 'vram_free_mb': 8192}
            for i, luid in enumerate((A, B))]})}
        with patch.dict(app._DOCTOR_CACHE, data=doc), patch.dict(app._GPU_LIVE_CACHE, clear=True), \
             patch.object(app, '_find_nvidia_smi', side_effect=AssertionError('wrong backend')), \
             patch.object(mem, 'live', side_effect=[{'mem_used_gb': 4., 'mem_shared_gb': .25}, {}, {}]) as live:
            g = app._gpu_live(1)
            self.assertEqual(g['mem_used_gb'], 4.)
            self.assertEqual(g['mem_shared_gb'], .25)
            self.assertIsNone(g['util'])
            self.assertEqual(g, app._gpu_live(1))
            live.assert_called_once_with(B, False)
            self.assertIsNone(app._gpu_live(0)['mem_used_gb'])
            doc['gpus'][1]['adapter_luid'] = A
            self.assertIsNone(app._gpu_live(1)['mem_used_gb'])
            self.assertFalse(app._gpu_live(3)['ok'])
            self.assertEqual(live.call_count, 3)
