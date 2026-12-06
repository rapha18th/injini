"""Deze-1 verifier v0: what changed in a machine's sound, measured against its own baseline.

Two jobs, one set of measurements.

  evidence(baseline, current, sr)    Measure the change and write it as claims. Each claim is a
                                     number with its own baseline spread, and the claims render as
                                     a <physics> block and one plain sentence. Abstains when the
                                     audio cannot support a reading.
  verify_claims(claims, baseline, current, sr)
                                     Score claims that someone else wrote (a person, a template, a
                                     language model) against the audio. This is the reward a
                                     Deze-1 language layer will be trained against: a physical
                                     claim the audio does not support earns nothing.

Everything is deterministic NumPy and SciPy. No model, no training, no network.

All audio is analysed at one rate (16 kHz) after a steep anti-alias filter, so a phone master at
44.1 or 48 kHz and a benchmark clip at 16 kHz give the same claims for the same sound. Every
primitive reads 30 Hz to 7.6 kHz. Recordings made below 16 kHz are refused.

Primitives, each read per segment so the baseline carries its own variation:
  level        broadband level in dB
  bands        third-octave band shape: each band against the median of the other bands
  tones        tonal peaks in the long-term spectrum, prominence over a local floor
  speed        a shift of the whole tonal family (operating state, not a fault)
  periodicity  envelope autocorrelation of the 1 to 7.6 kHz band: impacts with a rate
  impulsive    kurtosis of the 1 to 7.6 kHz band: sharp, spiky events
  timbre       spectral centroid and spectral flatness, 50 Hz to 7.6 kHz

A claim needs three things: a z of at least Z against the baseline's own variation (the larger
of the segment spread and the clip-to-clip spread), an absolute size a person could hear, and a
z beyond anything the same quantity reached when each baseline clip was checked against the
others (leave-one-out). The verifier says what changed. It never says why: "a new tone at
1,240 Hz" is a measurement, "a bearing is failing" is a hypothesis it marks unverifiable.

Usage:
  python src/deze_verify.py --baseline healthy1.wav healthy2.wav healthy3.wav --current today.wav
  python src/deze_verify.py --baseline healthy*.wav --current today.wav --json out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

SCHEMA = "deze.evidence/0"
VERSION = "0.3.0"

SR = 16000              # analysis rate for everything
MIN_INPUT_SR = 16000    # recordings below this cannot cover the analysis band
LOW_HZ, TOP_HZ = 30.0, 7600.0   # the band every primitive reads
SEG = 1.0               # seconds per segment for level, band, timbre and tone-consistency statistics
ENV_SEG = 2.0           # seconds per segment for periodicity
MIN_CURRENT = 3.0       # seconds
MIN_BASELINE = 6.0      # seconds, summed over baseline clips
MIN_SEGMENTS = 6        # SEG segments the baseline needs
CLIP_LTAS_MIN = 4.0     # seconds: shorter clips are too noisy for a per-clip tone absence test
SILENT_DB = 20.0        # a segment this far below the clip's median segment level is a pause or dropout
MAX_SILENT = 0.2        # share of dropped segments above which the reading abstains
TOO_QUIET_DBFS = -60.0  # median frame level below this: nothing to judge
CLIP_FRAC = 0.005       # share of samples at full scale that means a distorted recording
MAX_AMPLITUDE = 1e3     # samples beyond this are not audio
Z = 3.0                 # claim line in robust sigmas of the baseline's own variation
LOO_MARGIN = 1.25       # a claim must also beat the largest leave-one-out z of its quantity by this factor
SPREAD_FLOOR_DB = 0.5   # floor on a dB spread
BAND_DB = 3.0           # a band claim must also move at least this much against the other bands
LEVEL_DB = 2.0
TONE_PROM_DB = 8.0      # a new tone stands this far above its local floor
TONE_ABSENT_DB = 4.0    # and less than this near the same frequency in every baseline clip
TONE_DROP_DB = 6.0      # and at least this much below the tone
TONE_SEG_SHARE = 0.6    # and stands out in at least this share of segments
TONE_DRIFT_HZ = 4.0     # how far a healthy tone may wander and still count as the same tone
SPEED_RATIO = 0.02      # a tonal family moving 2 percent or more together is a speed change
PERIOD_MIN = 0.30       # periodicity strength (normalised autocorrelation) a claim needs
PERIOD_GAIN = 0.15      # and its rise over the baseline
RATE_LO, RATE_HI = 2.0, 100.0   # impact rates in Hz
HIGH_HZ = 1000.0        # periodicity and impulsiveness read 1 kHz to TOP_HZ
ENV_FS = 4000           # envelope rate for the autocorrelation
KURT_MIN = 4.5          # Gaussian noise is 3
CENTROID_FRAC = 0.10
FLATNESS_DELTA = 0.05
BAND_NPER = 4096        # band and per-segment spectra: 3.9 Hz bins, 7 averages per segment
LTAS_NPER = 8192        # long-term spectrum: 2 Hz bins
MIN_BAND_BINS = 3
MAX_DB = 60.0           # claims beyond this are implausible


# ---------------------------------------------------------------- audio

def load(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return x.mean(axis=1), int(sr)


_AA: dict = {}


def to_rate(x: np.ndarray, sr: int, target: int = SR) -> np.ndarray:
    """Resample. Going down, a steep elliptic low-pass first, so nothing above about 8.4 kHz
    folds back into the band the primitives read."""
    sr, target = int(sr), int(target)
    if sr == target:
        return x
    if target < sr:
        if sr not in _AA:
            _AA[sr] = signal.ellip(10, 0.2, 90, 0.97 * target / 2, btype="low", fs=sr, output="sos")
        x = signal.sosfiltfilt(_AA[sr], x)
    g = math.gcd(sr, target)
    return signal.resample_poly(x, target // g, sr // g)


def _as_mono_float(v) -> np.ndarray:
    a = np.asarray(v)
    if a.dtype.kind in "iu":
        info = np.iinfo(a.dtype)
        a = (a.astype(np.float64) - (info.max + 1 + info.min) / 2) / ((info.max - info.min + 1) / 2)
    elif a.dtype.kind != "f":
        raise TypeError(f"audio must be numeric, got {a.dtype}")
    a = a.astype(np.float64)
    if a.ndim == 2:
        if not (a.shape[1] <= 8 and a.shape[0] > a.shape[1]):
            raise ValueError("a 2-D array must be (samples, channels); pass several clips as a list")
        a = a.mean(axis=1)
    if a.ndim != 1:
        raise ValueError("audio must be 1-D (mono) or 2-D (samples, channels)")
    return a


def _as_clips(x) -> list[np.ndarray]:
    """A list or tuple is a set of clips. Anything else is one clip."""
    if isinstance(x, (list, tuple)):
        if len(x) and all(isinstance(v, (int, float, np.integer, np.floating)) for v in x[:16]):
            return [_as_mono_float(x)]
        return [_as_mono_float(v) for v in x]
    return [_as_mono_float(x)]


def _sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()[:16]


def _robust(v, floor: float = 0.0) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return 0.0, max(floor, 1e-9)
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    return med, max(mad, floor, 1e-9)


def _finite_or_none(v, nd: int = 1):
    return round(float(v), nd) if v is not None and math.isfinite(float(v)) else None


def _segments(x: np.ndarray, seconds: float) -> list[np.ndarray]:
    n = int(seconds * SR)
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n)]


def _db_power(seg: np.ndarray) -> float:
    s = seg - seg.mean()
    return float(10 * np.log10(np.mean(s * s) + 1e-20))


# ---------------------------------------------------------------- spectra

def _spec(seg: np.ndarray, nper: int) -> tuple[np.ndarray, np.ndarray]:
    nper = min(nper, len(seg))
    return signal.welch(seg - seg.mean(), fs=SR, window="hann", nperseg=nper, noverlap=nper // 2, scaling="spectrum")


_F_BAND = np.fft.rfftfreq(BAND_NPER, 1 / SR)
_F_LTAS = np.fft.rfftfreq(LTAS_NPER, 1 / SR)


def _bands() -> np.ndarray:
    """Third-octave band edges between 44 Hz and TOP_HZ that hold at least MIN_BAND_BINS bins."""
    centres = 1000.0 * 2.0 ** (np.arange(-13, 14) / 3.0)
    lo, hi = centres / 2 ** (1 / 6), centres * 2 ** (1 / 6)
    out = [(a, b) for a, b in zip(lo, hi)
           if a >= 44.0 and b <= TOP_HZ and ((_F_BAND >= a) & (_F_BAND < b)).sum() >= MIN_BAND_BINS]
    return np.array(out)


EDGES = _bands()
_SOS_HIGH = signal.butter(4, [HIGH_HZ, TOP_HZ], btype="bandpass", fs=SR, output="sos")


def _bandpass_high(seg: np.ndarray) -> np.ndarray:
    return signal.sosfiltfilt(_SOS_HIGH, seg - seg.mean())


def _periodicity(seg: np.ndarray) -> tuple[float, float]:
    """(strength, rate Hz) of the shortest strong envelope period in the high band.

    Unbiased autocorrelation of the Hilbert envelope at 4 kHz. Among the autocorrelation peaks
    within 0.85 of the strongest, the shortest lag is the period; a parabola refines it. A
    period shorter than 1/RATE_HI is out of range and returns nothing rather than a folded rate.
    """
    env = np.abs(signal.hilbert(_bandpass_high(seg)))
    env = signal.resample_poly(env, ENV_FS, SR)
    env = env - env.mean()
    n = len(env)
    if n < 8 or not np.any(env):
        return 0.0, 0.0
    ac = signal.correlate(env, env, mode="full", method="fft")[n - 1:]
    ac = ac / (n - np.arange(n))
    ac = ac / (ac[0] + 1e-20)
    hi = min(int(ENV_FS / RATE_LO), n // 2)
    below = np.where(ac[:hi] < 0.2)[0]
    if len(below) == 0:
        return 0.0, 0.0
    start = int(below[0])
    peaks, _ = signal.find_peaks(ac[start:hi + 1])
    if len(peaks) == 0:
        return 0.0, 0.0
    peaks = peaks + start
    hmax = ac[peaks].max()
    k = int(peaks[ac[peaks] >= 0.85 * hmax].min())
    if k < ENV_FS / RATE_HI * 0.95:
        return 0.0, 0.0
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1] if k + 1 < n else ac[k]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    lag = k + float(np.clip(off, -0.5, 0.5))
    return float(y1), float(ENV_FS / lag)


def _prominence(f: np.ndarray, db: np.ndarray) -> np.ndarray:
    """dB above a running median floor about 50 Hz wide."""
    df = f[1] - f[0]
    k = max(5, int(round(50.0 / df)) | 1)
    return db - signal.medfilt(db, kernel_size=k)


def _tol(hz: float) -> float:
    return max(3.0, 0.02 * hz)


def _in_range(hz: float) -> bool:
    return LOW_HZ <= hz <= TOP_HZ


def _local_max(prom: np.ndarray) -> np.ndarray:
    m = np.zeros(len(prom), dtype=bool)
    m[1:-1] = (prom[1:-1] >= prom[:-2]) & (prom[1:-1] >= prom[2:])
    return m


def _peak_near(f: np.ndarray, prom: np.ndarray, hz: float, need: float) -> tuple[float, float]:
    """(frequency, prominence) of the tonal peak a claim at hz refers to.

    The nearest true local maximum inside the matching tolerance that clears `need`. No fallback
    to a skirt bin, so one tone resolves to one peak.
    """
    m = (f >= hz - _tol(hz)) & (f <= hz + _tol(hz)) & _local_max(prom) & (prom >= need)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return hz, 0.0
    i = idx[np.argmin(np.abs(f[idx] - hz))]
    return float(f[i]), float(prom[i])


def _prom_bin(f: np.ndarray, prom: np.ndarray, hz: float, bins: int = 2, widen: bool = True) -> float:
    """Prominence near hz: a couple of bins, widened to TONE_DRIFT_HZ for presence tests."""
    df = f[1] - f[0]
    w = max(bins, int(round(min(0.005 * hz, TONE_DRIFT_HZ) / df))) if widen else bins
    i = int(np.argmin(np.abs(f - hz)))
    return float(prom[max(0, i - w):i + w + 1].max())


def _peaks(f: np.ndarray, prom: np.ndarray, min_db: float) -> list[tuple[float, float]]:
    df = f[1] - f[0]
    idx, _ = signal.find_peaks(prom, height=min_db, distance=max(1, int(round(10.0 / df))))
    return [(float(f[i]), float(prom[i])) for i in idx if _in_range(f[i])]


# ---------------------------------------------------------------- one recording, measured

@dataclass
class Clip:
    seconds: float
    level: np.ndarray            # dB per SEG segment (pauses dropped)
    bands: np.ndarray            # dB, segments x bands
    centroid: np.ndarray
    flatness: np.ndarray
    kurtosis: np.ndarray
    period: np.ndarray           # strength per ENV_SEG segment
    rate: np.ndarray             # Hz per ENV_SEG segment
    ltas_p: np.ndarray           # long-term power spectrum (linear), on _F_LTAS
    seg_spec: list = field(default_factory=list)   # (f, prominence) per SEG segment
    seg_clip: np.ndarray = None
    env_clip: np.ndarray = None
    clip_ltas: list = field(default_factory=list)  # (f, prominence) of each clip of CLIP_LTAS_MIN s or more
    frames: np.ndarray = None    # 64 ms frame levels, dB
    clip_frac: float = 0.0
    dropped: float = 0.0         # share of segments dropped as pauses or dropouts
    finite: bool = True
    src_sr: int = SR             # lowest input rate behind this measurement
    sha: str = ""
    n_clips: int = 1
    loo: dict = field(default_factory=dict)        # largest leave-one-out |z| per quantity
    loo_tones: list = field(default_factory=list)  # frequencies that came and went inside the baseline

    @property
    def ltas_f(self) -> np.ndarray:
        return _F_LTAS[: len(self.ltas_p)]

    @property
    def ltas_db(self) -> np.ndarray:
        return 10 * np.log10(self.ltas_p + 1e-20)

    @property
    def frame_level(self) -> float:
        return float(np.median(self.frames)) if self.frames is not None and len(self.frames) else -200.0

    @property
    def shape(self) -> np.ndarray:
        return _shape(self.bands)


def _shape(bands: np.ndarray) -> np.ndarray:
    """Each band against the median of the other bands, per segment."""
    out = np.empty_like(bands)
    for j in range(bands.shape[1]):
        out[:, j] = bands[:, j] - np.median(np.delete(bands, j, axis=1), axis=1)
    return out


def _empty(seconds: float, finite: bool, src_sr: int) -> Clip:
    z = np.zeros(0)
    return Clip(seconds=seconds, level=z, bands=np.zeros((0, len(EDGES))), centroid=z, flatness=z, kurtosis=z,
                period=z, rate=z, ltas_p=np.zeros(len(_F_LTAS)), seg_clip=np.zeros(0, dtype=int),
                env_clip=np.zeros(0, dtype=int), frames=z, finite=finite, src_sr=src_sr)


def measure_one(x: np.ndarray, src_sr: int = SR) -> Clip:
    """Measure one recording that is already at SR. Pauses and dropouts are left out."""
    n = len(x)
    if n == 0 or not np.all(np.isfinite(x)) or np.max(np.abs(x)) > MAX_AMPLITUDE:
        return _empty(n / SR, n > 0 and bool(np.all(np.isfinite(x))) and np.max(np.abs(x)) <= MAX_AMPLITUDE, src_sr)
    segs = _segments(x, SEG)
    lv = np.array([_db_power(s) for s in segs])
    med = float(np.median(lv)) if len(lv) else -200.0
    keep = (lv >= max(TOO_QUIET_DBFS, med - SILENT_DB)) if len(lv) else np.zeros(0, dtype=bool)
    tmask = (_F_BAND >= 50.0) & (_F_BAND <= TOP_HZ)
    bands, cent, flat, kurt, seg_spec = [], [], [], [], []
    for seg in (s for s, k in zip(segs, keep) if k):
        f, p = _spec(seg, BAND_NPER)
        bands.append([10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-20) for lo, hi in EDGES])
        pt, ft = p[tmask], f[tmask]
        cent.append(float((ft * pt).sum() / (pt.sum() + 1e-20)))
        flat.append(float(np.exp(np.mean(np.log(pt + 1e-20))) / (np.mean(pt) + 1e-20)))
        h = _bandpass_high(seg)
        kurt.append(float(np.mean(h ** 4) / (np.mean(h ** 2) ** 2 + 1e-20)))
        seg_spec.append((f, _prominence(f, 10 * np.log10(p + 1e-20))))
    period, rate = [], []
    for seg in _segments(x, ENV_SEG):
        if _db_power(seg) >= max(TOO_QUIET_DBFS, med - SILENT_DB):
            s, r = _periodicity(seg)
            period.append(s)
            rate.append(r)
    fl = int(0.064 * SR)
    fr = x[: n // fl * fl].reshape(-1, fl)
    frames = 10 * np.log10(((fr - fr.mean(1, keepdims=True)) ** 2).mean(1) + 1e-20) if len(fr) else np.zeros(0)
    fl_, lp = _spec(x, LTAS_NPER)
    if len(lp) != len(_F_LTAS):   # a clip shorter than one LTAS window: put it on the common grid
        lp = np.interp(_F_LTAS, fl_, lp)
    nb = int(keep.sum())
    clip_ltas = []
    if n / SR >= CLIP_LTAS_MIN:
        clip_ltas.append((_F_LTAS, _prominence(_F_LTAS, 10 * np.log10(lp + 1e-20))))
    return Clip(seconds=n / SR, level=lv[keep], bands=np.array(bands).reshape(-1, len(EDGES)), centroid=np.array(cent),
                flatness=np.array(flat), kurtosis=np.array(kurt), period=np.array(period), rate=np.array(rate),
                ltas_p=lp, seg_spec=seg_spec, seg_clip=np.zeros(nb, dtype=int), env_clip=np.zeros(len(period), dtype=int),
                clip_ltas=clip_ltas, frames=frames, clip_frac=float(np.mean(np.abs(x) >= 0.999)),
                dropped=float(1 - keep.mean()) if len(keep) else 0.0, finite=True, src_sr=src_sr, sha=_sha(x))


def combine(clips: list[Clip]) -> Clip:
    """Pool several measured recordings into one baseline, keeping which clip each segment came from."""
    if len(clips) == 1:
        return clips[0]
    w = np.array([c.seconds for c in clips])
    lp = (np.stack([c.ltas_p for c in clips]) * w[:, None]).sum(0) / max(w.sum(), 1e-9)
    cat = lambda name: np.concatenate([getattr(c, name) for c in clips]) if clips else np.zeros(0)
    return Clip(seconds=float(w.sum()), level=cat("level"), bands=np.concatenate([c.bands for c in clips]),
                centroid=cat("centroid"), flatness=cat("flatness"), kurtosis=cat("kurtosis"), period=cat("period"),
                rate=cat("rate"), ltas_p=lp, seg_spec=[s for c in clips for s in c.seg_spec],
                seg_clip=np.concatenate([np.full(len(c.level), i, dtype=int) for i, c in enumerate(clips)]),
                env_clip=np.concatenate([np.full(len(c.period), i, dtype=int) for i, c in enumerate(clips)]),
                clip_ltas=[s for c in clips for s in c.clip_ltas], frames=cat("frames"),
                clip_frac=float(np.average([c.clip_frac for c in clips], weights=np.maximum(w, 1e-9))),
                dropped=float(np.average([c.dropped for c in clips], weights=np.maximum(w, 1e-9))),
                finite=all(c.finite for c in clips), src_sr=min(c.src_sr for c in clips),
                sha=hashlib.sha256("".join(c.sha for c in clips).encode()).hexdigest()[:16], n_clips=len(clips))


_ENROL_CACHE: "OrderedDict[tuple, Clip]" = OrderedDict()


def enrol(clips, sr: int) -> Clip:
    """Measure a healthy baseline once, with leave-one-out calibration when it has 4 or more clips.

    Each baseline clip is checked against the others. The largest |z| each quantity reaches there
    is how far this healthy machine wanders on its own; a later claim must go beyond it. Tones
    that appear or vanish between healthy clips are recorded and never claimed. Results are cached
    by content, so scoring many claims against one baseline enrols it once.
    """
    raw = _as_clips(clips)
    key = (int(sr), tuple(_sha(x) for x in raw))
    if key in _ENROL_CACHE:
        _ENROL_CACHE.move_to_end(key)
        return _ENROL_CACHE[key]
    b = calibrate([measure_one(to_rate(x, sr), int(sr)) for x in raw])
    _ENROL_CACHE[key] = b
    while len(_ENROL_CACHE) > 16:
        _ENROL_CACHE.popitem(last=False)
    return b


def calibrate(singles: list[Clip]) -> Clip:
    """Pool measured baseline recordings and run the leave-one-out calibration on them."""
    b = combine(singles)
    if len(singles) >= 4 and b.finite:
        loo: dict = {}
        tones: list = []
        for i in range(len(singles)):
            rest = combine([s for j, s in enumerate(singles) if j != i])
            if _gate(rest, singles[i]):
                continue
            t = _measure_all(rest, singles[i])
            for k, z in t["_z"].items():
                loo[k] = max(loo.get(k, 0.0), abs(z))
            tones += [h for h, _ in t["_tones_new"]] + [h for h, _ in t["_tones_lost"]]
        b.loo, b.loo_tones = loo, tones
    return b


# ---------------------------------------------------------------- comparison

def _spread(base: np.ndarray, groups, floor: float) -> float:
    """The larger of the segment spread and, with 3 or more clips, the spread of the clip medians."""
    _, seg = _robust(base, floor)
    if groups is None or len(groups) != len(base):
        return seg
    ids = np.unique(groups)
    if len(ids) < 3:
        return seg
    _, between = _robust([np.median(base[groups == g]) for g in ids], floor)
    return max(seg, between)


def _z(cur: np.ndarray, base: np.ndarray, floor: float, groups=None) -> tuple[float, float, float, float]:
    mb = float(np.median(base))
    mc = float(np.median(cur))
    return mb, mc, mc - mb, (mc - mb) / _spread(base, groups, floor)


def _gate(b: Clip, c: Clip) -> str | None:
    for name, k in (("baseline", b), ("current clip", c)):
        if not k.finite:
            return f"{name} contains invalid samples (NaN, infinity or values far beyond full scale)"
        if k.src_sr < MIN_INPUT_SR:
            return f"{name} was recorded at {k.src_sr} Hz; record at {MIN_INPUT_SR // 1000} kHz or more"
    for name, k in (("baseline", b), ("current clip", c)):
        if not (k.frame_level >= TOO_QUIET_DBFS):
            return f"{name} is too quiet ({k.frame_level:.0f} dBFS); move the phone closer"
        if k.clip_frac > CLIP_FRAC:
            return f"{name} is distorted ({100 * k.clip_frac:.1f}% of samples at full scale); move the phone back"
        if k.dropped > MAX_SILENT:
            return f"the machine stopped or the {name} dropped out for {100 * k.dropped:.0f}% of it; record it running steadily"
    if c.seconds < MIN_CURRENT:
        return f"current clip is {math.floor(c.seconds * 10) / 10:.1f} s; record at least {MIN_CURRENT:.0f} s"
    if b.seconds < MIN_BASELINE or len(b.level) < MIN_SEGMENTS:
        return f"baseline holds {len(b.level)} usable seconds; enrol at least {MIN_BASELINE:.0f} s of healthy sound"
    if len(b.period) < 2:
        return f"baseline needs at least two stretches of {ENV_SEG:.0f} s or more inside single clips for the impact reading"
    if len(c.period) < 1:
        return f"current clip needs at least {ENV_SEG:.0f} s of steady sound for the impact reading"
    return None


def _seg_share(c: Clip, hz: float, min_db: float) -> float:
    if not c.seg_spec:
        return 0.0
    return float(np.mean([_prom_bin(f, p, hz, 1, widen=False) >= min_db for f, p in c.seg_spec]))


def _speed(b: Clip, c: Clip) -> dict | None:
    pb = sorted(_peaks(b.ltas_f, _prominence(b.ltas_f, b.ltas_db), 10.0), key=lambda t: -t[1])[:8]
    pc = _peaks(c.ltas_f, _prominence(c.ltas_f, c.ltas_db), 10.0)
    ratios = []
    for hz, _ in pb:
        cands = [h for h, _ in pc if abs(h / hz - 1) <= 0.12]
        if cands:
            ratios.append(min(cands, key=lambda h: abs(h / hz - 1)) / hz)
    if len(ratios) < 3:
        return None
    med, mad = _robust(ratios)
    if abs(med - 1) >= SPEED_RATIO and mad <= 0.01:
        return {"ratio": med, "matched_peaks": len(ratios)}
    return None


def _baseline_clip_proms(b: Clip) -> list:
    return b.clip_ltas or [(b.ltas_f, _prominence(b.ltas_f, b.ltas_db))]


def _moved(src: Clip, dst: Clip, hz: float) -> bool:
    """Is the peak at hz in `dst` a tone of `src` that drifted, rather than a different tone?

    Look for `src` tones within the matching tolerance of hz. If one of them is still standing in
    `dst`, the peak at hz is an extra tone beside it (a sideband, say). If none of them is, the
    peak at hz is most likely that tone moved, and no new or lost tone is claimed.
    """
    ps = _prominence(src.ltas_f, src.ltas_db)
    pd = _prominence(dst.ltas_f, dst.ltas_db)
    near = [h for h, _ in _peaks(src.ltas_f, ps, TONE_PROM_DB / 2) if TONE_DRIFT_HZ < abs(h - hz) <= _tol(hz)]
    return bool(near) and not any(_prom_bin(dst.ltas_f, pd, h) >= TONE_PROM_DB / 2 for h in near)


def _is_new_tone(b: Clip, c: Clip, hz: float, pr: float) -> bool:
    return (_in_range(hz) and pr >= TONE_PROM_DB
            and all(_prom_bin(f, p, hz) < min(TONE_ABSENT_DB, pr - TONE_DROP_DB) for f, p in _baseline_clip_proms(b))
            and _seg_share(c, hz, TONE_PROM_DB / 2) >= TONE_SEG_SHARE
            and not _moved(b, c, hz))


def _is_lost_tone(b: Clip, c: Clip, hz: float, pr: float) -> bool:
    pc = _prominence(c.ltas_f, c.ltas_db)
    return (_in_range(hz) and pr >= TONE_PROM_DB
            and all(_prom_bin(f, p, hz) >= TONE_PROM_DB / 2 for f, p in _baseline_clip_proms(b))
            and _prom_bin(c.ltas_f, pc, hz) < min(TONE_ABSENT_DB, pr - TONE_DROP_DB)
            and _seg_share(b, hz, TONE_PROM_DB / 2) >= TONE_SEG_SHARE
            and not _moved(c, b, hz))


def _period_fires(b: Clip, t: dict) -> bool:
    P = t["period"]
    return bool(P["cur"] >= PERIOD_MIN and P["cur"] - P["base"] >= PERIOD_GAIN and P["z"] >= _line(b, "period")
                and P["rates_ok"])


def _impact_harmonic(hz: float, t: dict, b: Clip) -> bool:
    """A tone at a multiple of a measured impact rate is the impacts' own spectrum, not a new tone."""
    if not _period_fires(b, t):
        return False
    r = t["period"]["rate_hz"]
    n = round(hz / r)
    return n >= 2 and abs(hz - n * r) <= max(_tol(hz), 0.05 * r)


def _measure_all(b: Clip, c: Clip) -> dict:
    """Every quantity, unrounded, with z values keyed for leave-one-out calibration."""
    t: dict = {"_z": {}}
    mb, mc, d, z = _z(c.level, b.level, SPREAD_FLOOR_DB, b.seg_clip)
    t["level"] = {"base_db": mb, "cur_db": mc, "delta_db": d, "z": z}
    t["_z"]["level"] = z
    sb, sc = b.shape, c.shape
    rows = []
    for j, (lo, hi) in enumerate(EDGES):
        _, _, raw, _ = _z(c.bands[:, j], b.bands[:, j], SPREAD_FLOOR_DB, b.seg_clip)
        _, _, rel, zr = _z(sc[:, j], sb[:, j], SPREAD_FLOOR_DB, b.seg_clip)
        rows.append({"band_hz": [float(lo), float(hi)], "raw_db": raw, "rel_db": rel, "rel_z": zr})
        t["_z"][f"band{j}"] = zr
    t["bands"] = rows
    pc = _prominence(c.ltas_f, c.ltas_db)
    pbl = _prominence(b.ltas_f, b.ltas_db)
    t["_tones_new"] = [(h, p) for h, p in _peaks(c.ltas_f, pc, TONE_PROM_DB) if _is_new_tone(b, c, h, p)]
    t["_tones_lost"] = [(h, p) for h, p in _peaks(b.ltas_f, pbl, TONE_PROM_DB) if _is_lost_tone(b, c, h, p)]
    t["period"] = {"base": float(np.median(b.period)) if len(b.period) else 0.0,
                   "cur": float(np.median(c.period)) if len(c.period) else 0.0,
                   "spread": _spread(b.period, b.env_clip, 0.03)}
    strong = c.period >= PERIOD_MIN
    rate = float(np.median(c.rate[strong])) if strong.any() else 0.0
    t["period"]["rate_hz"] = rate
    t["period"]["rates_ok"] = bool(strong.sum() >= max(1, len(c.period) // 2) and rate > 0 and
                                   float(np.median(np.abs(c.rate[strong] / rate - 1))) <= 0.10)
    zp = (t["period"]["cur"] - t["period"]["base"]) / t["period"]["spread"]
    t["period"]["z"] = zp
    t["_z"]["period"] = zp
    for key, arr_c, arr_b, floor in (("kurtosis", c.kurtosis, b.kurtosis, 0.2), ("centroid", c.centroid, b.centroid, 10.0),
                                     ("flatness", c.flatness, b.flatness, 0.01)):
        mb, mc, d, z = _z(arr_c, arr_b, floor, b.seg_clip)
        t[key] = {"base": mb, "cur": mc, "delta": d, "z": z}
        t["_z"][key] = z
    return t


def _line(b: Clip, key: str) -> float:
    """The z a claim on this quantity must reach: Z, or beyond the baseline's own leave-one-out wander."""
    return max(Z, LOO_MARGIN * b.loo.get(key, 0.0))


def _near_loo_tone(b: Clip, hz: float) -> bool:
    return any(abs(hz - h) <= _tol(h) for h in b.loo_tones)


def _band_name(lo: float, hi: float) -> str:
    fmt = lambda v: f"{v / 1000:.1f} kHz" if v >= 1000 else f"{v:.0f} Hz"
    return f"{fmt(lo)} to {fmt(hi)}"


def claims_from(b: Clip, c: Clip) -> tuple[list[dict], dict, str | None]:
    """Claims, the unrounded measurement table, and an abstain reason (or None)."""
    gate = _gate(b, c)
    if gate:
        return [], {}, gate
    speed = _speed(b, c)
    if speed:
        r = round(speed["ratio"], 3)
        cl = {"kind": "speed_shift", "ratio": r,
              "text": f"The whole tonal pattern moved {100 * (r - 1):+.1f}% in frequency: the machine is running at a "
                      f"different speed or load than at enrolment."}
        return [cl], {"speed": speed}, "operating state differs from the baseline; re-check at the enrolled state"
    t = _measure_all(b, c)
    t["speed"] = None
    claims: list[dict] = []

    L = t["level"]
    if abs(L["z"]) >= _line(b, "level") and abs(L["delta_db"]) >= LEVEL_DB:
        d = round(L["delta_db"], 1)
        claims.append({"kind": "level_delta", "delta_db": d, "z": round(L["z"], 1),
                       "text": f"Overall level {'rose' if d > 0 else 'fell'} {abs(d):.1f} dB ({abs(L['z']):.1f} sigma)."})

    shape = [r for j, r in enumerate(t["bands"])
             if abs(r["rel_z"]) >= _line(b, f"band{j}") and abs(r["rel_db"]) >= BAND_DB and np.sign(r["raw_db"]) == np.sign(r["rel_db"])]
    for r in sorted(shape, key=lambda r: -abs(r["rel_z"]))[:3]:
        lo, hi = r["band_hz"]
        d = round(r["rel_db"], 1)
        claims.append({"kind": "band_delta", "band_hz": [round(lo), round(hi)], "delta_db": d, "z": round(r["rel_z"], 1),
                       "text": f"The {_band_name(lo, hi)} band {'rose' if d > 0 else 'fell'} {abs(d):.1f} dB against "
                               f"the rest of the spectrum ({abs(r['rel_z']):.1f} sigma)."})

    ok_tone = lambda h: not _near_loo_tone(b, h) and not _impact_harmonic(h, t, b)
    def distinct(tones, n):
        out = []
        for h, p in sorted(tones, key=lambda v: -v[1]):
            if all(abs(h - o) > _tol(min(h, o)) for o, _ in out):
                out.append((h, p))
        return out[:n]
    new = distinct([(h, p) for h, p in t["_tones_new"] if ok_tone(h)], 2)
    lost = distinct([(h, p) for h, p in t["_tones_lost"] if ok_tone(h)], 1)
    for hz, pr in new:
        claims.append({"kind": "new_tone", "hz": round(hz, 1), "prominence_db": round(pr, 1),
                       "text": f"A new tone at {hz:,.0f} Hz stands {pr:.0f} dB above the floor; the baseline had none there."})
    for hz, pr in lost:
        claims.append({"kind": "lost_tone", "hz": round(hz, 1), "prominence_db": round(pr, 1),
                       "text": f"The tone at {hz:,.0f} Hz in the baseline ({pr:.0f} dB above the floor) is gone."})

    P = t["period"]
    if _period_fires(b, t):
        claims.append({"kind": "periodic_impulse", "rate_hz": round(P["rate_hz"], 2), "strength": round(P["cur"], 2),
                       "text": f"Repeating impacts at {P['rate_hz']:.1f} per second appeared above 1 kHz "
                               f"(periodicity {P['cur']:.2f} against {P['base']:.2f} in the baseline)."})

    K = t["kurtosis"]
    if K["z"] >= _line(b, "kurtosis") and K["cur"] >= KURT_MIN:
        claims.append({"kind": "impulsiveness", "kurtosis": round(K["cur"], 2), "z": round(K["z"], 1),
                       "text": f"The sound above 1 kHz turned spiky: kurtosis {K['cur']:.1f} against {K['base']:.1f} "
                               f"({K['z']:.1f} sigma)."})
    C = t["centroid"]
    if abs(C["z"]) >= _line(b, "centroid") and abs(C["delta"]) >= CENTROID_FRAC * C["base"]:
        claims.append({"kind": "centroid_shift", "delta_hz": round(C["delta"]), "z": round(C["z"], 1),
                       "text": f"The sound got {'brighter' if C['delta'] > 0 else 'duller'}: spectral centre moved "
                               f"{abs(C['delta']):,.0f} Hz ({abs(C['z']):.1f} sigma)."})
    F = t["flatness"]
    if abs(F["z"]) >= _line(b, "flatness") and abs(F["delta"]) >= FLATNESS_DELTA:
        claims.append({"kind": "flatness_shift", "delta": round(F["delta"], 3), "z": round(F["z"], 1),
                       "text": f"The sound became {'more noise-like (broadband)' if F['delta'] > 0 else 'more tonal'}: "
                               f"flatness {F['cur']:.2f} against {F['base']:.2f}."})
    return claims, t, None


def _public(t: dict) -> dict:
    """The measurement table for JSON: rounded, private keys dropped, no NaN or infinity."""
    def r(v):
        if isinstance(v, dict):
            return {k: r(x) for k, x in v.items() if not k.startswith("_")}
        if isinstance(v, (list, tuple)):
            return [r(x) for x in v]
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (float, np.floating)):
            return round(float(v), 3) if math.isfinite(v) else None
        if isinstance(v, (int, np.integer)):
            return int(v)
        return v
    out = r(t)
    if "_tones_new" in t:
        out["tones"] = {"new": [[round(h, 1), round(p, 1)] for h, p in t["_tones_new"]],
                        "lost": [[round(h, 1), round(p, 1)] for h, p in t["_tones_lost"]]}
    return out


def _sentence(claims: list[dict], abstain: str | None) -> str:
    if abstain:
        return f"No reading: {abstain}."
    if not claims:
        return "Within this machine's own normal, on this phone, at this state."
    kinds = {c["kind"] for c in claims}
    parts = []
    if kinds & {"periodic_impulse", "impulsiveness"}:
        parts.append("a new knocking or ticking")
    if "new_tone" in kinds:
        parts.append("a new whine or tone")
    if "lost_tone" in kinds:
        parts.append("a tone that used to be there is gone")
    if kinds & {"band_delta", "centroid_shift", "flatness_shift"}:
        parts.append("a change in the character of the sound")
    if "level_delta" in kinds:
        parts.append("a change in loudness")
    return "Changed since the baseline: " + "; ".join(parts) + ". Have a specialist check it."


def measure(baseline, current, sr: int) -> tuple[Clip, Clip]:
    """baseline: a Clip from enrol(), or recordings at sr. current: a Clip, or one recording at sr."""
    b = baseline if isinstance(baseline, Clip) else enrol(baseline, sr)
    if isinstance(current, Clip):
        return b, current
    xs = _as_clips(current)
    if len(xs) != 1:
        raise ValueError("current must be one recording")
    return b, measure_one(to_rate(xs[0], sr), int(sr))


def evidence(baseline, current, sr: int) -> dict:
    """The full evidence record for one check."""
    b, c = measure(baseline, current, sr)
    claims, table, abstain = claims_from(b, c)
    for i, cl in enumerate(claims, 1):
        cl["id"] = f"c{i}"
    lines = [f"- {cl['text']}" for cl in claims]
    if abstain:
        lines.append(f"- Abstain: {abstain}.")
    physics = "<physics>\n" + ("\n".join(lines) if lines else "- No measured change beyond the baseline's own variation.") + "\n</physics>"
    return {"schema": SCHEMA, "version": VERSION, "analysis_sr": SR, "input_sr": int(sr),
            "baseline": {"seconds": _finite_or_none(b.seconds), "clips": b.n_clips, "sha": b.sha,
                         "level_dbfs": _finite_or_none(b.frame_level), "calibrated": bool(b.loo), "input_sr": b.src_sr},
            "current": {"seconds": _finite_or_none(c.seconds), "sha": c.sha, "level_dbfs": _finite_or_none(c.frame_level),
                        "dropped": _finite_or_none(c.dropped, 2), "input_sr": c.src_sr},
            "abstain": abstain, "claims": claims, "measurements": _public(table),
            "physics": physics, "sentence": _sentence(claims, abstain)}


# ---------------------------------------------------------------- claim checking (the reward)

VERIFIABLE = {"level_delta", "band_delta", "new_tone", "lost_tone", "speed_shift", "periodic_impulse",
              "impulsiveness", "centroid_shift", "flatness_shift"}
NEEDS = {"level_delta": ("delta_db",), "band_delta": ("band_hz", "delta_db"), "new_tone": ("hz",), "lost_tone": ("hz",),
         "speed_shift": ("ratio",), "periodic_impulse": ("rate_hz",), "impulsiveness": ("kurtosis",),
         "centroid_shift": ("delta_hz",), "flatness_shift": ("delta",)}


def _num(v) -> float | None:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _valid(cl) -> str | None:
    """None if the claim is well formed, else why not. Only the measured fields are allowed:
    free text, causes or extra keys on a measurable claim make it malformed."""
    if not isinstance(cl, dict) or not isinstance(cl.get("kind"), str):
        return "a claim must be a dict with a string 'kind'"
    k = cl["kind"]
    if k not in VERIFIABLE:
        return None
    extra = set(cl) - {"kind", "id"} - set(NEEDS[k])
    if extra:
        return f"unexpected fields {sorted(extra)}; send only kind and {list(NEEDS[k])}"
    for key in NEEDS[k]:
        if key not in cl:
            return f"missing '{key}'"
    if k == "band_delta":
        bh = cl["band_hz"]
        if not isinstance(bh, (list, tuple)) or len(bh) != 2:
            return "band_hz must be [lo, hi]"
        lo, hi = _num(bh[0]), _num(bh[1])
        if lo is None or hi is None or not (0 < lo < hi) or hi / lo > 2 ** (1 / 3) * 1.15:
            return "band_hz must be one third-octave band"
    for key in NEEDS[k]:
        if key == "band_hz":
            continue
        v = _num(cl[key])
        if v is None:
            return f"'{key}' must be a finite number"
        if key in ("hz", "rate_hz", "ratio", "kurtosis") and v <= 0:
            return f"'{key}' must be positive"
        if key == "delta_db" and abs(v) > MAX_DB:
            return f"'{key}' is implausible"
    return None


def _close(measured: float, claimed: float, floor: float, frac: float = 0.25) -> bool:
    return np.sign(measured) == np.sign(claimed) and abs(measured - claimed) <= max(floor, frac * abs(measured))


def _check(cl: dict, b: Clip, c: Clip, t: dict) -> tuple[str, str, tuple]:
    """(verdict, why, identity) for one valid claim. The same gates evidence() applies."""
    k = cl["kind"]
    if k not in VERIFIABLE:
        return "unverifiable", f"'{k}' is not a measurable acoustic quantity", (k,)
    if k == "speed_shift":
        return "unsupported", "no speed shift measured", (k,)
    if k == "level_delta":
        L, want = t["level"], float(cl["delta_db"])
        ok = abs(L["z"]) >= _line(b, "level") and abs(L["delta_db"]) >= LEVEL_DB and _close(L["delta_db"], want, 1.5)
        return ("supported" if ok else "unsupported"), f"measured {L['delta_db']:+.1f} dB, z {L['z']:+.1f}", (k,)
    if k == "band_delta":
        lo, hi = float(cl["band_hz"][0]), float(cl["band_hz"][1])
        best, frac = None, 0.0
        for j, r in enumerate(t["bands"]):
            a, z_ = r["band_hz"]
            ov = max(0.0, min(hi, z_) - max(lo, a)) / (z_ - a)
            if ov > frac:
                best, frac = j, ov
        if best is None or frac < 0.5:
            return "unsupported", "no measured band matches the claim", (k, None)
        r, want = t["bands"][best], float(cl["delta_db"])
        ok = abs(r["rel_z"]) >= _line(b, f"band{best}") and abs(r["rel_db"]) >= BAND_DB and \
            np.sign(r["raw_db"]) == np.sign(r["rel_db"]) and _close(r["rel_db"], want, 1.5)
        return ("supported" if ok else "unsupported"), \
            f"band {round(r['band_hz'][0])}-{round(r['band_hz'][1])} Hz {r['rel_db']:+.1f} dB, z {r['rel_z']:+.1f}", (k, best, np.sign(want))
    if k in ("new_tone", "lost_tone"):
        hz = float(cl["hz"])
        if not _in_range(hz):
            return "unsupported", f"{hz:.0f} Hz is outside the {LOW_HZ:.0f} Hz to {TOP_HZ:.0f} Hz the verifier reads", (k, None)
        src = c if k == "new_tone" else b
        at, here = _peak_near(src.ltas_f, _prominence(src.ltas_f, src.ltas_db), hz, TONE_PROM_DB)
        test = _is_new_tone if k == "new_tone" else _is_lost_tone
        ok = here > 0 and _in_range(at) and test(b, c, at, here) and not _near_loo_tone(b, at) and not _impact_harmonic(at, t, b)
        return ("supported" if ok else "unsupported"), f"peak {at:.0f} Hz at {here:.1f} dB", (k, round(at, 1))
    if k == "periodic_impulse":
        P, want = t["period"], float(cl["rate_hz"])
        ok = _period_fires(b, t) and abs(P["rate_hz"] / want - 1) <= 0.08
        return ("supported" if ok else "unsupported"), f"periodicity {P['cur']:.2f} (base {P['base']:.2f}) at {P['rate_hz']:.1f} Hz", (k,)
    if k == "impulsiveness":
        K, want = t["kurtosis"], float(cl["kurtosis"])
        ok = K["z"] >= _line(b, "kurtosis") and K["cur"] >= KURT_MIN and abs(K["cur"] - want) <= max(1.0, 0.25 * K["cur"])
        return ("supported" if ok else "unsupported"), f"kurtosis {K['cur']:.1f}, z {K['z']:+.1f}", (k,)
    if k == "centroid_shift":
        C, want = t["centroid"], float(cl["delta_hz"])
        ok = abs(C["z"]) >= _line(b, "centroid") and abs(C["delta"]) >= CENTROID_FRAC * C["base"] and _close(C["delta"], want, 50.0)
        return ("supported" if ok else "unsupported"), f"centre moved {C['delta']:+.0f} Hz, z {C['z']:+.1f}", (k,)
    F, want = t["flatness"], float(cl["delta"])
    ok = abs(F["z"]) >= _line(b, "flatness") and abs(F["delta"]) >= FLATNESS_DELTA and _close(F["delta"], want, 0.02)
    return ("supported" if ok else "unsupported"), f"flatness moved {F['delta']:+.3f}, z {F['z']:+.1f}", (k,)


def _same(a: tuple, b: tuple) -> bool:
    """Do two claim identities refer to the same measured thing? Tones within tolerance are one tone."""
    if a is None or b is None or a[0] != b[0]:
        return False
    if a[0] in ("new_tone", "lost_tone") and a[1] is not None and b[1] is not None:
        return abs(a[1] - b[1]) <= _tol(min(a[1], b[1]))
    return a == b


def verify_claims(claims, baseline, current, sr: int, abstained: bool = False) -> dict:
    """Score claims against the audio. Range -1 to +1.

    Per claim: +1 supported, -1 unsupported, malformed or a duplicate, -0.5 unverifiable (a part, a
    cause). Precision is the mean. When the audio holds measured changes, the score is
    0.7 x precision + 0.3 x recall, recall being the share of the verifier's own claims that a
    supported claim covers. With no measured change, the score is precision alone, so every
    invented claim costs.

    When the audio supports no reading, only two answers earn +1: an abstention, or (when the
    machine runs at another speed) exactly one correct speed_shift claim. Anything else earns -1.
    Abstaining while also making claims is a contradiction: -1. An abstention when a change was
    measured earns -0.5; an explicit empty answer when nothing changed earns +1.
    """
    if claims is None:
        claims = []
    if not isinstance(claims, (list, tuple)):
        return {"reward": -1.0, "verdicts": [], "note": "claims must be a list"}
    if abstained and claims:
        return {"reward": -1.0, "verdicts": [], "note": "abstained and claimed at once"}
    b, c = measure(baseline, current, sr)
    mine, t, gate = claims_from(b, c)
    if gate:
        if not claims:
            return {"reward": 1.0, "verdicts": [], "note": f"correct abstention: {gate}"}
        speed = mine[0] if mine and mine[0]["kind"] == "speed_shift" else None
        one = claims[0] if len(claims) == 1 else None
        ok = (speed is not None and one is not None and not _valid(one) and one["kind"] == "speed_shift"
              and abs(float(one["ratio"]) - speed["ratio"]) <= 0.01)
        return {"reward": 1.0 if ok else -1.0,
                "verdicts": [{"claim": cl, "verdict": "supported" if ok else "unsupported", "why": gate} for cl in claims]}
    if not claims:
        return {"reward": -0.5 if mine else 1.0, "verdicts": [],
                "note": "missed a measured change" if mine else "correct: nothing changed"}
    out, verdicts, seen, score = [], [], [], 0.0
    for cl in claims:
        bad = _valid(cl)
        if bad:
            v, why, ident = "unsupported", f"malformed claim: {bad}", None
        else:
            try:
                v, why, ident = _check(cl, b, c, t)
            except Exception as exc:  # a claim must never crash the reward
                v, why, ident = "unsupported", f"malformed claim: {exc}", None
        if ident is not None and v != "unverifiable":
            if any(_same(ident, s) for s in seen):
                v, why = "unsupported", "duplicate of an earlier claim"
            seen.append(ident)
        score += {"supported": 1.0, "unsupported": -1.0, "unverifiable": -0.5}[v]
        verdicts.append((cl, v, ident))
        out.append({"claim": cl, "verdict": v, "why": why})
    precision = score / len(claims)
    if not mine:
        return {"reward": round(precision, 3), "verdicts": out, "precision": round(precision, 3), "recall": None}
    good = [ident for _, v, ident in verdicts if v == "supported"]
    covered = []
    for m in mine:
        _, _, im = _check(m, b, c, t)
        covered.append(any(_same(im, g) for g in good))
    recall = float(np.mean(covered))
    reward = 0.7 * precision + 0.3 * (2 * recall - 1)
    return {"reward": round(reward, 3), "verdicts": out, "precision": round(precision, 3), "recall": round(recall, 3)}


# ---------------------------------------------------------------- audio swap

def strip(claims: list[dict]) -> list[dict]:
    """Claims as a policy would send them: kind and the measured fields only."""
    return [{k: v for k, v in cl.items() if k == "kind" or k in NEEDS.get(cl["kind"], ())} for cl in claims]


def swap_check(baseline, current, swapped, sr: int) -> dict:
    """The claims written for `current`, scored against `current` and against a swapped clip."""
    b = baseline if isinstance(baseline, Clip) else enrol(baseline, sr)
    ev = evidence(b, current, sr)
    claims = strip(ev["claims"])
    if not claims or ev["abstain"]:
        return {"claims": 0, "note": "no claims to swap"}
    return {"claims": len(claims),
            "reward_original": verify_claims(claims, b, current, sr)["reward"],
            "reward_swapped": verify_claims(claims, b, swapped, sr)["reward"]}


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", nargs="+", required=True, help="healthy recordings of this machine, same state")
    ap.add_argument("--current", required=True, help="the recording to check")
    ap.add_argument("--json", help="write the full evidence record here")
    a = ap.parse_args(argv)
    singles = []
    for p in a.baseline:
        x, s = load(p)
        singles.append(measure_one(to_rate(x, s), s))
    x, s = load(a.current)
    b = calibrate(singles)
    ev = evidence(b, measure_one(to_rate(x, s), s), SR)
    ev["input_sr"] = s
    print(ev["physics"])
    print(ev["sentence"])
    if a.json:
        text = json.dumps(ev, indent=1, allow_nan=False)
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
