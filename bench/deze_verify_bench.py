"""Bench the Deze-1 verifier v0 on public DCASE clips.

Three readings per machine type, each against a six-clip healthy baseline:

  real       held-out normal clips and anomalous clips: how often the verifier makes a claim
             (a claim on a normal clip is a false claim)
  injected   held-out normal clips with one known change added (a tone, impacts, a band gain,
             a level step): does the verifier name the right change in the right place
  swap       the claims written for an anomalous clip, scored against that clip and against a
             swapped clip: the reward must fall when the audio is not the audio the claims describe

Usage:
  python bench/deze_verify_bench.py --dcase20 <dir with fan/ pump/> --dcase24 <dir with train/ gt/ and type folders> \
      --out bench/deze_verify_results.json

Data is public (DCASE 2020 Task 2 dev and DCASE 2024 Task 2 eval with released ground truth). It is not
committed; point the flags at local copies.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))
import deze_verify as V  # noqa: E402

N_BASE = 6
N_INJECT = 10


def _read(p, sr):
    x, s = V.load(p)
    return V.to_rate(x, s, sr)


def sets_dcase20(root, kind):
    tr = sorted(glob.glob(os.path.join(root, kind, "train", "normal_*.wav")))
    an = sorted(glob.glob(os.path.join(root, kind, "test", "anomaly_*.wav")))
    return tr[:N_BASE], tr[N_BASE:], an


def sets_dcase24(root, kind):
    tr = sorted(glob.glob(os.path.join(root, "train", kind, "train", "*source*normal*.wav")))
    lab = {r[0]: int(r[1]) for r in csv.reader(open(os.path.join(root, "gt", "ground_truth_data", f"ground_truth_{kind}_section_00_test.csv")))}
    dom = {r[0]: int(r[1]) for r in csv.reader(open(os.path.join(root, "gt", "ground_truth_domain", f"ground_truth_{kind}_section_00_test.csv")))}
    test = sorted(glob.glob(os.path.join(root, kind, "test", "*.wav")))
    src = [p for p in test if dom.get(os.path.basename(p)) == 0]
    nor = [p for p in src if lab.get(os.path.basename(p)) == 0]
    an = [p for p in src if lab.get(os.path.basename(p)) == 1]
    return tr[:N_BASE], nor, an


# ------------------------------------------------------------ injected changes (known truth)

def inj_tone(x, sr, rng):
    hz = float(rng.uniform(400, 0.35 * sr))
    rms = np.sqrt(np.mean(x ** 2))
    t = np.arange(len(x)) / sr
    return x + 10 ** (-14 / 20) * rms * np.sqrt(2) * np.sin(2 * np.pi * hz * t), {"kind": "new_tone", "hz": hz}


def inj_impacts(x, sr, rng):
    rate = float(rng.choice([5.0, 9.0, 13.0, 23.0]))
    rms = np.sqrt(np.mean(x ** 2))
    n = int(0.004 * sr)
    burst = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.0008 * sr))
    burst = signal.sosfilt(signal.butter(4, 2000, btype="highpass", fs=sr, output="sos"), burst)
    burst *= 4 * rms / (np.abs(burst).max() + 1e-12)
    y = x.copy()
    for s in np.arange(0, len(x) - n, sr / rate).astype(int):
        y[s:s + n] += burst
    return y, {"kind": "periodic_impulse", "rate_hz": rate}


def inj_band(x, sr, rng):
    edges = V.EDGES
    lo, hi = edges[int(rng.integers(len(edges) // 3, len(edges) - 2))]
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[(f >= lo) & (f < hi)] *= 10 ** (6 / 20)
    return np.fft.irfft(X, n=len(x)), {"kind": "band_delta", "band_hz": [float(lo), float(hi)], "delta_db": 6.0}


def inj_level(x, sr, rng):
    return x * 10 ** (6 / 20), {"kind": "level_delta", "delta_db": 6.0}


INJECT = {"tone": inj_tone, "impacts": inj_impacts, "band": inj_band, "level": inj_level}


def matches(claims, truth):
    for c in claims:
        if c["kind"] != truth["kind"]:
            continue
        k = truth["kind"]
        if k == "new_tone" and abs(c["hz"] - truth["hz"]) <= V._tol(truth["hz"]):
            return True
        if k == "periodic_impulse" and abs(c["rate_hz"] / truth["rate_hz"] - 1) <= 0.10:
            return True
        if k == "band_delta" and c["band_hz"][1] > truth["band_hz"][0] and c["band_hz"][0] < truth["band_hz"][1] and c["delta_db"] > 0:
            return True
        if k == "level_delta" and c["delta_db"] > 0:
            return True
    return False


# ------------------------------------------------------------ bench

def auc(scores_pos, scores_neg):
    if not scores_pos or not scores_neg:
        return None
    s = np.array(scores_pos)[:, None] - np.array(scores_neg)[None, :]
    return float(((s > 0).sum() + 0.5 * (s == 0).sum()) / s.size)


def change_score(ev):
    return sum(abs(c.get("z", 3.0)) for c in ev["claims"]) if not ev["abstain"] else 0.0


def bench_type(name, base_p, norm_p, anom_p, other_p, sr, seed=0):
    rng = np.random.default_rng(seed)
    b = V.enrol([_read(p, sr) for p in base_p], sr)
    out = {"type": name, "n_baseline": len(base_p), "n_normal": len(norm_p), "n_anomaly": len(anom_p)}
    evs_n = [V.evidence(b, _read(p, sr), sr) for p in norm_p]
    evs_a = [V.evidence(b, _read(p, sr), sr) for p in anom_p]
    rate = lambda evs: float(np.mean([bool(e["claims"]) and not e["abstain"] for e in evs])) if evs else None
    abst = lambda evs: float(np.mean([bool(e["abstain"]) for e in evs])) if evs else None
    out["real"] = {"claim_rate_normal": rate(evs_n), "claim_rate_anomaly": rate(evs_a),
                   "abstain_normal": abst(evs_n), "abstain_anomaly": abst(evs_a),
                   "auc_change_score": auc([change_score(e) for e in evs_a], [change_score(e) for e in evs_n]),
                   "kinds_anomaly": {}, "kinds_normal": {}}
    for e in evs_a:
        for c in e["claims"]:
            out["real"]["kinds_anomaly"][c["kind"]] = out["real"]["kinds_anomaly"].get(c["kind"], 0) + 1
    for e in evs_n:
        for c in e["claims"]:
            out["real"]["kinds_normal"][c["kind"]] = out["real"]["kinds_normal"].get(c["kind"], 0) + 1

    clean = [p for p, e in zip(norm_p, evs_n) if not e["claims"] and not e["abstain"]][:N_INJECT]
    inj = {}
    for key, fn in INJECT.items():
        hits, extra, n = 0, 0, 0
        for p in clean:
            x = _read(p, sr)
            y, truth = fn(x, sr, rng)
            ev = V.evidence(b, y, sr)
            n += 1
            hits += matches(ev["claims"], truth)
            extra += sum(1 for c in ev["claims"] if c["kind"] != truth["kind"])
        inj[key] = {"n": n, "recall": hits / n if n else None, "other_claims_per_clip": extra / n if n else None}
    out["injected"] = inj

    sw = []
    pool = [p for p in norm_p[:5]] + other_p[:5]
    for p, e in zip(anom_p, evs_a):
        if not e["claims"] or e["abstain"]:
            continue
        x = _read(p, sr)
        claims = V.strip(e["claims"])
        orig = V.verify_claims(claims, b, x, sr)["reward"]
        for q in pool:
            y = _read(q, sr)
            sw.append((orig, V.verify_claims(claims, b, y, sr)["reward"]))
        if len(sw) >= 60:
            break
    out["swap"] = {"pairs": len(sw), "reward_original": float(np.mean([a for a, _ in sw])) if sw else None,
                   "reward_swapped": float(np.mean([s for _, s in sw])) if sw else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcase20")
    ap.add_argument("--dcase24")
    ap.add_argument("--out", default="bench/deze_verify_results.json")
    a = ap.parse_args(argv)
    sr = 16000
    jobs = []
    if a.dcase20:
        for k in ("fan", "pump"):
            jobs.append((f"dcase20/{k}", *sets_dcase20(a.dcase20, k)))
    if a.dcase24:
        for k in ("3DPrinter", "AirCompressor", "BrushlessMotor", "HoveringDrone", "RoboticArm"):
            jobs.append((f"dcase24/{k}", *sets_dcase24(a.dcase24, k)))
    results = []
    for i, (name, bp, npth, ap_) in enumerate(jobs):
        other = jobs[(i + 1) % len(jobs)][2]
        r = bench_type(name, bp, npth, ap_, other, sr, seed=i)
        results.append(r)
        print(json.dumps({"type": name, "real": {k: v for k, v in r["real"].items() if not k.startswith("kinds")},
                          "injected": {k: v["recall"] for k, v in r["injected"].items()}, "swap": r["swap"]}), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"version": V.VERSION, "n_baseline_clips": N_BASE, "results": results}, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
