"""Time and extra peak memory of one synthesis case, in its own process.

    python bench/bench.py CACHE CASE [--order F|C] [--los z|x] [--old PATH_TO_spectral_cube_fused_dir]

CASE:
  line      synthetic transition-region line (O VI 1031-like G(T), m_u = 16), cube + moments
  moments   same line, moments only (cube=False)
  aia171    SDO/AIA 171 band response from bifrost-proto (validates against its emissivity)
  old       spectral-cube-proto's spectral_cube_fused.synthesize_fused on the same line

"extra_peak_GB" = peak RSS during the run (sampled every 2 ms by a separate process)
- RSS right before it, i.e. without the inputs.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
from timeit import default_timer as timer

import numpy as np
import psutil

MONITOR = """
import sys, threading, psutil
p = psutil.Process(int(sys.argv[1])); peak = [0]; stop = threading.Event()
def poll():
    while not stop.is_set():
        try: peak[0] = max(peak[0], p.memory_info().rss)
        except psutil.Error: break
        stop.wait(0.002)
th = threading.Thread(target=poll); th.start(); print("ready", flush=True)
sys.stdin.readline(); stop.set(); th.join(); print(peak[0])
"""

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import thinsynthesis as ts


def tr_line():
    lT = np.arange(3.5, 7.5 + 1e-9, 0.02)
    ln = np.arange(4.0, 14.0 + 1e-9, 0.05)
    G = 1e-24 * np.exp(-0.5 * ((lT[None, :] - 5.45) / 0.12) ** 2) * (1 - 0.03 * (ln[:, None] - 9))
    return ln, lT, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("case")
    ap.add_argument("--order", default="F")
    ap.add_argument("--los", default="z")
    ap.add_argument("--old", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--profile", default="bin")
    a = ap.parse_args()

    L = lambda n: np.load(os.path.join(a.cache, n + ".npy"))
    # copy from a memmap into the requested order: no large malloc'ed block is freed before
    # the run, so the RSS baseline is clean (the allocator cannot recycle it for the run)
    M = lambda n: np.array(np.load(os.path.join(a.cache, n + ".npy"), mmap_mode="r"), order=a.order)
    g = np.load(os.path.join(a.cache, "grid.npz"))
    T, ne, nh = M("tg"), M("ne"), M("nh")
    v = M("uz") if a.los == "z" else M("ux")
    coord = g["z"] if a.los == "z" else g["x"]
    dl = np.abs(np.gradient(coord))
    ln, lT, G = tr_line()

    if a.case in ("line", "moments"):
        R = ts.Response.line(lT, G, ln, m_u=15.999, lambda0=1031.912, name="O VI-like")
        run = lambda T, ne, nh, v: ts.synthesize(
            R,
            T,
            ne,
            v,
            nh=nh,
            los=a.los,
            coord=coord,
            dl=dl,
            cube=(a.case == "line"),
            dv=1.0,
            crop_rel=1e-6,
            profile=a.profile,
        )
    elif a.case == "aia171":
        from bifrost_proto.responses import InstrumentResponseTable

        t = InstrumentResponseTable("aia171")
        R = ts.Response.band(
            t.logt, np.asarray(t.table), t.logne, ne_outside="zero", units="DN cm5 s-1 pix-1", name="aia171"
        )
        run = lambda T, ne, nh, v: ts.synthesize(R, T, ne, nh=nh, los=a.los, coord=coord, dl=dl, refine=False)
    elif a.case == "old":
        sys.path.insert(0, a.old)
        import spectral_cube_fused as sf

        axis = -1 if a.los == "z" else -3
        run = lambda T, ne, nh, v: sf.synthesize_fused(
            T, ne, ne * nh, v, coord * 1e3, dl * 1e3, axis, 15.999, ln, lT, G, dv_kms=1.0
        )
    else:
        sys.exit("unknown case")

    ax = {"z": 2, "x": 0}[a.los]
    sl = [slice(0, 8)] * 3
    sl[ax] = slice(None)
    lay = np.asfortranarray if a.order == "F" else np.ascontiguousarray
    run(*(lay(x[tuple(sl)]) for x in (T, ne, nh, v)))  # JIT warm-up with the SAME layout
    gc.collect()

    # peak RSS sampled by a separate process during the run only
    rss0 = psutil.Process().memory_info().rss
    mon = subprocess.Popen(
        [sys.executable, "-c", MONITOR, str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    mon.stdout.readline()  # monitor ready
    t = timer()
    out = run(T, ne, nh, v)
    dt = timer() - t
    peak = int(mon.communicate("stop\n")[0].strip())
    res = {
        "case": a.case,
        "order": a.order,
        "los": a.los,
        "time_s": round(dt, 3),
        "inputs_GB": round(sum(x.nbytes for x in (T, ne, nh, v)) / 1e9, 2),
        "extra_peak_GB": round((peak - rss0) / 1e9, 3),
    }
    M0 = out["M0"] if a.case == "old" else out.M0
    if a.case != "old" and out.I is not None:
        res["nv"] = int(out.I.shape[-1])
        res["cube_order"] = "F" if out.I.flags.f_contiguous else "C"
        res["profile"] = a.profile
        res["t_vaxis_s"] = round(out.info["time_velocity_axis"], 3)
        res["flux_cube_over_M0"] = float(out.I.astype(np.float64).sum() / np.nansum(M0.astype(np.float64)))
    if a.case == "aia171":
        e = L("aia171")
        if a.los == "z":
            ref = np.tensordot(e.astype(np.float64), dl * 1e8, axes=([2], [0]))
        else:
            ref = np.tensordot(e.astype(np.float64), dl * 1e8, axes=([0], [0]))
        m = ref > 1e-3 * ref.max()
        res["aia171_vs_bifrost_proto_max_rel"] = float(np.max(np.abs(M0[m] - ref[m]) / ref[m]))
        res["aia171_vs_bifrost_proto_median_rel"] = float(np.median(np.abs(M0[m] - ref[m]) / ref[m]))
    if a.save:
        np.save(a.save, np.asarray(M0, dtype=np.float32))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
