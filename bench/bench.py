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
from numba import njit, prange


@njit(parallel=True, cache=True)
def _synthetic_absorbers(T, nh, sig, o0, o1, o2):
    """Synthetic H I / He I / He II populations from n_H and T, written in place (no 3D
    temporaries, so the RSS baseline stays clean): into o0, o1, o2 if sig[0] < 0, else
    alpha = sum sig_i n_i into o0 (o1, o2 unused)."""
    for i in prange(T.size):
        t = T[i]
        fHeI = 1.0 / (1.0 + (t / 2.5e4) ** 6)
        n_hi = nh[i] / (1.0 + (t / 1.5e4) ** 6)
        n_hei = 0.085 * nh[i] * fHeI
        n_heii = 0.085 * nh[i] * (1.0 - fHeI) / (1.0 + (t / 8.0e4) ** 6)
        if sig[0] < 0.0:
            o0[i] = n_hi
            o1[i] = n_hei
            o2[i] = n_heii
        else:
            o0[i] = sig[0] * n_hi + sig[1] * n_hei + sig[2] * n_heii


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
import thinsynthesis as ts  # noqa: E402  (after the sys.path insert)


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
    ap.add_argument("--absorb", default="none", choices=["none", "alpha", "pops"])
    ap.add_argument("--conserve", action="store_true", help="conserve_density=True")
    ap.add_argument("--no-refine", action="store_true", help="refine=False (isolates the read cost)")
    a = ap.parse_args()

    def L(n):
        return np.load(os.path.join(a.cache, n + ".npy"))

    # copy from a memmap into the requested order: no large malloc'ed block is freed before
    # the run, so the RSS baseline is clean (the allocator cannot recycle it for the run)
    def M(n):
        return np.array(np.load(os.path.join(a.cache, n + ".npy"), mmap_mode="r"), order=a.order)

    g = np.load(os.path.join(a.cache, "grid.npz"))
    T, ne, nh = M("tg"), M("ne"), M("nh")
    v = M("uz") if a.los == "z" else M("ux")
    coord = g["z"] if a.los == "z" else g["x"]
    dl = np.abs(np.gradient(coord))
    ln, lT, G = tr_line()

    # Absorbers at 195.119 A. This snapshot has no non-equilibrium H/He populations
    # (do_hion = do_helium = 0), so SYNTHETIC ones are built from n_H and T, and the line is
    # the O VI-like G(T) moved to 195.119 A: an artificial case to time the absorption paths,
    # with no physical meaning.
    extra = {}
    if a.absorb != "none":
        n_buf = 3 if a.absorb == "pops" else 1
        bufs = [np.empty_like(T) for _ in range(n_buf)]  # same memory order as T
        sig = np.array([ts.sigma_bf_cm2(195.119, sp) for sp in ("HI", "HeI", "HeII")])
        if a.absorb == "pops":
            sig[:] = -1.0  # write the populations themselves

        def flat(x):
            return x.reshape(-1, order="A")

        _synthetic_absorbers(flat(T), flat(nh), sig, *(flat(b) for b in bufs + bufs[:1] * (3 - n_buf)))
        if a.absorb == "pops":
            extra["opacity"] = ts.Opacity.bf_h_he(195.119, n_HI=bufs[0], n_HeI=bufs[1], n_HeII=bufs[2])
        else:
            extra["alpha"] = bufs[0]
    if a.conserve:
        extra["conserve_density"] = True
    if a.no_refine and a.case in ("line", "moments"):
        extra["refine"] = False

    if a.case in ("line", "moments"):
        if a.absorb == "none":
            R = ts.Response.line(lT, G, ln, m_u=15.999, lambda0=1031.912, name="O VI-like")
        else:  # ARTIFICIAL: the O VI-like G(T) placed at the opacity wavelength, for timing only
            R = ts.Response.line(lT, G, ln, m_u=15.999, lambda0=195.119, name="synthetic timing case")

        def run(T, ne, nh, v):
            return ts.synthesize(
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
                **extra,
            )
    elif a.case == "aia171":
        from bifrost_proto.responses import InstrumentResponseTable

        t = InstrumentResponseTable("aia171")
        R = ts.Response.band(
            t.logt, np.asarray(t.table), t.logne, ne_outside="zero", units="DN cm5 s-1 pix-1", name="aia171"
        )

        def run(T, ne, nh, v):
            return ts.synthesize(R, T, ne, nh=nh, los=a.los, coord=coord, dl=dl, refine=False, **extra)
    elif a.case == "old":
        sys.path.insert(0, a.old)
        import spectral_cube_fused as sf

        axis = -1 if a.los == "z" else -3

        def run(T, ne, nh, v):
            return sf.synthesize_fused(
                T, ne, ne * nh, v, coord * 1e3, dl * 1e3, axis, 15.999, ln, lT, G, dv_kms=1.0
            )
    else:
        sys.exit("unknown case")

    ax = {"z": 2, "x": 0}[a.los]
    sl = [slice(0, 8)] * 3
    sl[ax] = slice(None)
    lay = np.asfortranarray if a.order == "F" else np.ascontiguousarray
    full_extra = dict(extra)  # warm-up with sliced absorbers, then restore the full ones
    if "alpha" in extra:
        extra["alpha"] = lay(extra["alpha"][tuple(sl)])
    if "opacity" in extra:
        extra["opacity"] = ts.Opacity.bf_h_he(
            195.119,
            **{
                f"n_{sp}": lay(p[tuple(sl)])
                for sp, p in zip(("HI", "HeI", "HeII"), full_extra["opacity"].populations)
            },
        )
    run(*(lay(x[tuple(sl)]) for x in (T, ne, nh, v)))  # JIT warm-up with the SAME layout
    extra.update(full_extra)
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
        "absorb": a.absorb,
        "conserve_density": a.conserve,
        "refine": a.case in ("line", "moments") and not a.no_refine,  # aia171 runs with refine=False
        "order": a.order,
        "los": a.los,
        "time_s": round(dt, 3),
        "inputs_GB": round(sum(x.nbytes for x in (T, ne, nh, v)) / 1e9, 2),
        "absorber_inputs_GB": round(
            sum(x.nbytes for x in extra.get("opacity", ts.Opacity.grey(T)).populations) / 1e9
            if "opacity" in extra
            else (extra["alpha"].nbytes / 1e9 if "alpha" in extra else 0.0),
            2,
        ),
        "extra_peak_GB": round((peak - rss0) / 1e9, 3),
    }
    M0 = out["M0"] if a.case == "old" else out.M0
    if a.case != "old" and out.I is not None:
        res["nv"] = int(out.I.shape[-1])
        res["cube_order"] = "F" if out.I.flags.f_contiguous else "C"
        res["profile"] = a.profile
        res["t_vaxis_s"] = round(out.info["time_velocity_axis"], 3)
        # float64 accumulation, one plane at a time (no full-size temporary); dv = 1 km/s
        flux = sum(np.nansum(out.I[i], dtype=np.float64) for i in range(out.I.shape[0])) * 1.0
        res["flux_cube_over_M0"] = float(flux / np.nansum(M0, dtype=np.float64))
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
