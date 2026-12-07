"""SI-SNR and STOI of lab takes recorded with the CIStream app.

Per scene the app records:
  speech  - speech only (reference at the phone microphone)
  noise   - noise only
  mix     - speech + noise, once per processing mode

For every mix take the script aligns the microphone input and the streamed output
to the speech reference and reports SI-SNR in, SI-SNR out, the improvement, STOI in/out
and the input SNR from the speech-only and noise-only levels. Effort ratings from
sessions.csv are joined by take_id.

usage:
  python analyze_takes.py <unzipped export folder> [--out results.csv]
"""
import argparse
import csv
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

FS = 16000


def load(path):
    x, fs = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if fs != FS:
        g = gcd(int(fs), FS)
        x = resample_poly(x, FS // g, int(fs) // g).astype("float32")
    return x


def lag_of(x, ref):
    """Lag (samples) at which ref best matches x: x[n + lag] ~ ref[n]."""
    c = fftconvolve(x, ref[::-1], mode="full")
    return int(np.argmax(np.abs(c))) - (len(ref) - 1)


def overlap(x, ref, lag):
    """Cut x and ref to the samples where both exist after shifting by lag."""
    if lag >= 0:
        x = x[lag:]
    else:
        ref = ref[-lag:]
    n = min(len(x), len(ref))
    return x[:n], ref[:n]


def si_snr(est, ref):
    est = est - est.mean()
    ref = ref - ref.mean()
    s = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12) * ref
    e = est - s
    return 10 * np.log10((np.dot(s, s) + 1e-12) / (np.dot(e, e) + 1e-12))


def active_power(x, frame=320, thresh_db=-40):
    """Mean power of frames within thresh_db of the loudest frame (ignores pauses)."""
    n = len(x) // frame
    if n == 0:
        return float(np.mean(x ** 2))
    p = np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)
    keep = p > p.max() * 10 ** (thresh_db / 10)
    return float(p[keep].mean())


def stoi_or_none(ref, est):
    try:
        from pystoi import stoi
    except ImportError:
        return None
    return float(stoi(ref, est, FS, extended=False))


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    takes = read_csv(a.folder / "recordings.csv")
    if not takes:
        sys.exit(f"no recordings.csv in {a.folder}")
    ratings = {r["take_id"]: r for r in read_csv(a.folder / "sessions.csv") if r.get("take_id")}

    def latest(scene, kind):
        c = [t for t in takes if t["scene"] == scene and t["take_type"] == kind]
        return c[-1] if c else None

    rows = []
    for t in takes:
        if t["take_type"] != "mix":
            continue
        sp = latest(t["scene"], "speech")
        if sp is None:
            print(f"skip {t['take_id']}: no speech-only take for scene {t['scene']}")
            continue
        ref = load(a.folder / sp["input_file"])
        x_in = load(a.folder / t["input_file"])
        x_out = load(a.folder / t["output_file"])

        lag_in = lag_of(x_in, ref)
        xi, ri = overlap(x_in, ref, lag_in)
        lag_out = lag_of(x_out, ref)
        xo, ro = overlap(x_out, ref, lag_out)
        if min(len(xi), len(xo)) < FS:
            print(f"skip {t['take_id']}: less than 1 s overlap with the speech reference")
            continue

        snr_in = si_snr(xi, ri)
        snr_out = si_snr(xo, ro)

        input_snr = ""
        nz = latest(t["scene"], "noise")
        if nz is not None:
            pn = active_power(load(a.folder / nz["input_file"]))
            ps = active_power(ref)
            input_snr = f"{10 * np.log10(ps / pn):.2f}"

        st_in, st_out = stoi_or_none(ri, xi), stoi_or_none(ro, xo)
        r = ratings.get(t["take_id"], {})
        rows.append({
            "take_id": t["take_id"],
            "scene": t["scene"],
            "mode": t["mode"],
            "output_gain_db": t["output_gain_db"],
            "input_snr_db": input_snr,
            "si_snr_in_db": f"{snr_in:.2f}",
            "si_snr_out_db": f"{snr_out:.2f}",
            "si_snr_improvement_db": f"{snr_out - snr_in:.2f}",
            "stoi_in": "" if st_in is None else f"{st_in:.3f}",
            "stoi_out": "" if st_out is None else f"{st_out:.3f}",
            "processing_delay_ms": f"{(lag_out - lag_in) / FS * 1000:.1f}",
            "effort_rating": r.get("effort_rating", ""),
            "speech_reference": sp["take_id"],
        })

    if not rows:
        sys.exit("no mix take could be analysed")

    out = a.out or a.folder / "results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'scene':<12}{'mode':<14}{'in SNR':>8}{'SI-SNR in':>11}{'out':>8}{'impr.':>8}{'STOI in/out':>14}{'delay':>9}{'effort':>8}")
    for r in rows:
        st = f"{r['stoi_in']}/{r['stoi_out']}" if r["stoi_in"] else ""
        print(f"{r['scene']:<12}{r['mode']:<14}{r['input_snr_db']:>8}{r['si_snr_in_db']:>11}"
              f"{r['si_snr_out_db']:>8}{r['si_snr_improvement_db']:>8}{st:>14}"
              f"{r['processing_delay_ms']:>7}ms{r['effort_rating']:>8}")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
