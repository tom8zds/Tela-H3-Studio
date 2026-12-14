"""Read WDDM adapter memory counters without loading HIP in the Studio UI."""
from __future__ import annotations

import ctypes as ct
import os
import re


class _Value(ct.Structure):
    # PDH_FMT_COUNTERVALUE using its LARGE union member.
    _fields_ = [('status', ct.c_uint32), ('value', ct.c_int64)]


class _Item(ct.Structure):
    _fields_ = [('name', ct.c_wchar_p), ('counter', _Value)]


_INSTANCE = re.compile(r'luid_0x([0-9a-f]{1,8})_0x([0-9a-f]{1,8})_phys_([0-9]+)', re.I)
_MORE_DATA = 0x800007D2
_LARGE = 0x400


def _array(pdh, counter) -> dict[tuple[str, int], int | None]:
    size, count = ct.c_uint32(), ct.c_uint32()
    read = pdh.PdhGetFormattedCounterArrayW
    if read(counter, _LARGE, ct.byref(size), ct.byref(count), None) != _MORE_DATA:
        return {}
    if not 0 < size.value <= 4 << 20:
        return {}
    buf = ct.create_string_buffer(size.value)
    if read(counter, _LARGE, ct.byref(size), ct.byref(count), buf) or count.value * ct.sizeof(_Item) > len(buf):
        return {}
    result = {}
    for item in (_Item * count.value).from_buffer(buf):
        match = _INSTANCE.fullmatch(item.name or '')
        if not match:
            continue
        high, low, phys = match.groups()
        key = (high.lower().zfill(8) + low.lower().zfill(8), int(phys))
        v = item.counter
        result[key] = v.value if key not in result and v.status in (0, 1) and v.value >= 0 else None
    return result


def _read_counters():
    # AddEnglishCounter also works on localized Windows. These are gauges,
    # not rates, so both can share one sample without a sleep or subprocess.
    pdh = ct.WinDLL('pdh.dll')
    ptr, u32 = ct.c_void_p, ct.c_uint32
    for name, args in (
        ('PdhOpenQueryW', [ct.c_wchar_p, ct.c_size_t, ct.POINTER(ptr)]),
        ('PdhAddEnglishCounterW', [ptr, ct.c_wchar_p, ct.c_size_t, ct.POINTER(ptr)]),
        ('PdhCollectQueryData', [ptr]),
        ('PdhGetFormattedCounterArrayW', [ptr, u32, ct.POINTER(u32), ct.POINTER(u32), ptr]),
        ('PdhCloseQuery', [ptr]),
    ):
        func = getattr(pdh, name)
        func.argtypes, func.restype = args, u32
    query = ptr()
    if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
        return {}, {}
    try:
        handles = []
        for kind in ('Dedicated', 'Shared'):
            h = ptr()
            path = rf'\GPU Adapter Memory(*)\{kind} Usage'
            rc = pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(h))
            handles.append(None if rc else h)
        if pdh.PdhCollectQueryData(query):
            return {}, {}
        return tuple(_array(pdh, h) if h else {} for h in handles)
    finally:
        pdh.PdhCloseQuery(query)


def _select(dedicated, shared, luid: str, single: bool) -> dict:
    # Never infer a WDDM adapter index from a HIP ordinal. A linked adapter
    # with multiple physical nodes is ambiguous without a node mask.
    keys = dedicated.keys() | shared.keys()
    if luid:
        keys = {key for key in keys if key[0] == luid.lower()}
    elif not single:
        return {}
    if len(keys) != 1:
        return {}
    key = next(iter(keys))
    values = {'mem_used_gb': dedicated.get(key), 'mem_shared_gb': shared.get(key)}
    return {name: round(n / (1 << 30), 3) for name, n in values.items() if n is not None}


def live(luid: str, single: bool) -> dict:
    if os.name != 'nt':
        return {}
    try:
        return _select(*_read_counters(), luid, single)
    except (AttributeError, OSError, ValueError, ct.ArgumentError):
        return {}
