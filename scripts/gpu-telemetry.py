#!/usr/bin/env python3
"""Zero-sudo Apple Silicon (M1-M5) GPU MHz, Power (W), Active Residency %, and Throttle Telemetry.

Samples Apple's IOReport (`Energy Model` + `GPU Stats`) and maps GPU P-states against `pmgr`'s
`voltage-states9` DVFS table. Reusable across `vmlx-swift`, `vmlx-py`, `mlx-studio`, and `trex`.

Usage:
  python3 scripts/gpu-telemetry.py [--interval 1.0] [--samples 5]
  python3 scripts/gpu-telemetry.py --wrap -- <command ...>
"""

import argparse
import ctypes
import plistlib
import struct
import subprocess
import sys
import time

CF = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
IOR = ctypes.CDLL("/usr/lib/libIOReport.dylib")

c_void_p = ctypes.c_void_p
c_int32 = ctypes.c_int32
c_int64 = ctypes.c_int64
c_uint32 = ctypes.c_uint32
c_char_p = ctypes.c_char_p

CF.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
CF.CFStringCreateWithCString.restype = c_void_p
CF.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_int64, c_uint32]
CF.CFStringGetCString.restype = ctypes.c_bool
CF.CFRelease.argtypes = [c_void_p]
CF.CFDictionaryGetValue.argtypes = [c_void_p, c_void_p]
CF.CFDictionaryGetValue.restype = c_void_p
CF.CFArrayGetCount.argtypes = [c_void_p]
CF.CFArrayGetCount.restype = c_int64
CF.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_int64]
CF.CFArrayGetValueAtIndex.restype = c_void_p
CF.CFDictionaryCreateMutableCopy.argtypes = [c_void_p, c_int64, c_void_p]
CF.CFDictionaryCreateMutableCopy.restype = c_void_p

IOR.IOReportCopyChannelsInGroup.argtypes = [c_void_p, c_void_p, c_int64, c_int64, c_int64]
IOR.IOReportCopyChannelsInGroup.restype = c_void_p
IOR.IOReportMergeChannels.argtypes = [c_void_p, c_void_p, c_void_p]
IOR.IOReportCreateSubscription.argtypes = [c_void_p, c_void_p, ctypes.POINTER(c_void_p), c_int64, c_void_p]
IOR.IOReportCreateSubscription.restype = c_void_p
IOR.IOReportCreateSamples.argtypes = [c_void_p, c_void_p, c_void_p]
IOR.IOReportCreateSamples.restype = c_void_p
IOR.IOReportCreateSamplesDelta.argtypes = [c_void_p, c_void_p, c_void_p]
IOR.IOReportCreateSamplesDelta.restype = c_void_p
IOR.IOReportChannelGetGroup.argtypes = [c_void_p]
IOR.IOReportChannelGetGroup.restype = c_void_p
IOR.IOReportChannelGetSubGroup.argtypes = [c_void_p]
IOR.IOReportChannelGetSubGroup.restype = c_void_p
IOR.IOReportChannelGetChannelName.argtypes = [c_void_p]
IOR.IOReportChannelGetChannelName.restype = c_void_p
IOR.IOReportChannelGetUnitLabel.argtypes = [c_void_p]
IOR.IOReportChannelGetUnitLabel.restype = c_void_p
IOR.IOReportSimpleGetIntegerValue.argtypes = [c_void_p, c_int32]
IOR.IOReportSimpleGetIntegerValue.restype = c_int64
IOR.IOReportStateGetCount.argtypes = [c_void_p]
IOR.IOReportStateGetCount.restype = c_int32
IOR.IOReportStateGetNameForIndex.argtypes = [c_void_p, c_int32]
IOR.IOReportStateGetNameForIndex.restype = c_void_p
IOR.IOReportStateGetResidency.argtypes = [c_void_p, c_int32]
IOR.IOReportStateGetResidency.restype = c_int64

kCFStringEncodingUTF8 = 0x08000100


def cf_str(s: str):
    return CF.CFStringCreateWithCString(None, s.encode("utf-8"), kCFStringEncodingUTF8)


def py_str(cf_s) -> str:
    if not cf_s:
        return ""
    buf = ctypes.create_string_buffer(256)
    if CF.CFStringGetCString(cf_s, buf, 256, kCFStringEncodingUTF8):
        return buf.value.decode("utf-8", errors="replace")
    return ""


def read_gpu_dvfs_mhz():
    out = subprocess.check_output(["ioreg", "-ar", "-n", "pmgr"])
    pl = plistlib.loads(out)
    freqs = []

    def walk(node):
        if isinstance(node, dict):
            if "voltage-states9" in node and isinstance(node["voltage-states9"], bytes):
                raw = node["voltage-states9"]
                vals = struct.unpack("<" + "I" * (len(raw) // 4), raw)
                for i in range(0, len(vals), 2):
                    if vals[i] > 0:
                        freqs.append(vals[i] / 1e6)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for x in node:
                walk(x)

    walk(pl)
    return freqs


def setup_subscription():
    g_energy = cf_str("Energy Model")
    g_gpu = cf_str("GPU Stats")
    c_energy = IOR.IOReportCopyChannelsInGroup(g_energy, None, 0, 0, 0)
    c_gpu = IOR.IOReportCopyChannelsInGroup(g_gpu, None, 0, 0, 0)
    merged = CF.CFDictionaryCreateMutableCopy(None, 0, c_energy)
    IOR.IOReportMergeChannels(merged, c_gpu, None)
    sub_out = c_void_p()
    sub = IOR.IOReportCreateSubscription(None, merged, ctypes.byref(sub_out), 0, None)
    CF.CFRelease(g_energy)
    CF.CFRelease(g_gpu)
    CF.CFRelease(c_energy)
    CF.CFRelease(c_gpu)
    CF.CFRelease(merged)
    return sub, sub_out


def parse_delta(delta, dt_s: float, gpu_freqs_mhz):
    k_channels = cf_str("IOReportChannels")
    arr = CF.CFDictionaryGetValue(delta, k_channels)
    CF.CFRelease(k_channels)
    res = {"gpu_w": 0.0, "ane_w": 0.0, "cpu_w": 0.0, "gpu_mhz": 0.0, "gpu_active_pct": 0.0, "throttles": 0}
    if not arr:
        return res
    n = CF.CFArrayGetCount(arr)
    for i in range(n):
        ch = CF.CFArrayGetValueAtIndex(arr, i)
        grp = py_str(IOR.IOReportChannelGetGroup(ch))
        sub = py_str(IOR.IOReportChannelGetSubGroup(ch))
        name = py_str(IOR.IOReportChannelGetChannelName(ch))
        unit = py_str(IOR.IOReportChannelGetUnitLabel(ch))
        if grp == "Energy Model":
            val = IOR.IOReportSimpleGetIntegerValue(ch, 0)
            scale = 1e-3 if unit == "mJ" else (1e-6 if unit == "uJ" else (1e-9 if unit == "nJ" else 1.0))
            watts = (val * scale) / max(dt_s, 1e-6)
            if name == "GPU Energy":
                res["gpu_w"] += watts
            elif "ANE" in name:
                res["ane_w"] += watts
            elif name in ("CPU Energy", "ECPU", "PCPU") or name.startswith("CPU"):
                res["cpu_w"] += watts
        elif grp == "GPU Stats" and sub == "GPU Performance States":
            sc = IOR.IOReportStateGetCount(ch)
            total_ticks = 0
            active_ticks = 0
            weighted_mhz = 0.0
            p_idx = 0
            for s in range(sc):
                sname = py_str(IOR.IOReportStateGetNameForIndex(ch, s))
                r = IOR.IOReportStateGetResidency(ch, s)
                total_ticks += r
                if sname.upper() in ("OFF", "IDLE", "DOWN"):
                    continue
                freq = gpu_freqs_mhz[p_idx] if p_idx < len(gpu_freqs_mhz) else (gpu_freqs_mhz[-1] if gpu_freqs_mhz else 0.0)
                active_ticks += r
                weighted_mhz += r * freq
                p_idx += 1
            if total_ticks > 0:
                res["gpu_active_pct"] = 100.0 * active_ticks / total_ticks
            if active_ticks > 0:
                res["gpu_mhz"] = weighted_mhz / active_ticks
        elif grp == "GPU Stats" and sub == "GPU Throttler Counters" and "Total" in name:
            res["throttles"] += IOR.IOReportSimpleGetIntegerValue(ch, 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--wrap", action="store_true", help="Sample across the full lifetime of a wrapped command")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    freqs = read_gpu_dvfs_mhz()
    sub, sub_out = setup_subscription()

    if args.wrap:
        cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
        if not cmd:
            sys.exit("Usage: gpu-telemetry.py --wrap -- <command>")
        s0 = IOR.IOReportCreateSamples(sub, sub_out, None)
        t0 = time.monotonic()
        rc = subprocess.call(cmd)
        t1 = time.monotonic()
        s1 = IOR.IOReportCreateSamples(sub, sub_out, None)
        delta = IOR.IOReportCreateSamplesDelta(s0, s1, None)
        m = parse_delta(delta, t1 - t0, freqs)
        CF.CFRelease(s0)
        CF.CFRelease(s1)
        CF.CFRelease(delta)
        print(
            f"[GPU-TELEMETRY] wall={t1-t0:.3f}s gpu_active={m['gpu_active_pct']:.1f}% "
            f"gpu_mhz={m['gpu_mhz']:.0f}MHz (max={max(freqs) if freqs else 0:.0f}MHz) "
            f"gpu_power={m['gpu_w']:.2f}W cpu_power={m['cpu_w']:.2f}W ane_power={m['ane_w']:.2f}W "
            f"throttles={m['throttles']}",
            file=sys.stderr,
        )
        sys.exit(rc)

    prev = IOR.IOReportCreateSamples(sub, sub_out, None)
    t_prev = time.monotonic()
    for i in range(args.samples):
        time.sleep(args.interval)
        cur = IOR.IOReportCreateSamples(sub, sub_out, None)
        t_cur = time.monotonic()
        delta = IOR.IOReportCreateSamplesDelta(prev, cur, None)
        m = parse_delta(delta, t_cur - t_prev, freqs)
        CF.CFRelease(prev)
        CF.CFRelease(delta)
        prev, t_prev = cur, t_cur
        print(
            f"[{i+1}] gpu_active={m['gpu_active_pct']:.1f}% gpu_mhz={m['gpu_mhz']:.0f}MHz "
            f"gpu_power={m['gpu_w']:.2f}W cpu_power={m['cpu_w']:.2f}W ane_power={m['ane_w']:.2f}W "
            f"throttles={m['throttles']}"
        )
    CF.CFRelease(prev)


if __name__ == "__main__":
    main()
