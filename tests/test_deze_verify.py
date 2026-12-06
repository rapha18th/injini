"""Deze-1 verifier v0: known changes in, the right claims out; wrong claims scored down."""
import os
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "src"))
import deze_verify as V  # noqa: E402

SR = 16000


def machine(seconds=10.0, seed=0, f0=50.0, speed=1.0):
    """A synthetic machine: a harmonic hum, broadband noise, and slow level wander."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for k, a in enumerate([1.0, 0.6, 0.4, 0.3, 0.2, 0.15], start=1):
        x += a * np.sin(2 * np.pi * f0 * speed * k * t + rng.uniform(0, 2 * np.pi))
    x *= 0.02
    sos = signal.butter(2, [100, 6000], btype="bandpass", fs=SR, output="sos")
    x += 0.01 * signal.sosfilt(sos, rng.standard_normal(len(t)))
    x *= 1 + 0.03 * np.sin(2 * np.pi * 0.2 * t)
    return x


def baseline():
    return [machine(seed=s) for s in (1, 2)]


def add_tone(x, hz, amp=0.01):
    return x + amp * np.sin(2 * np.pi * hz * np.arange(len(x)) / SR)


def add_impacts(x, rate, amp=0.08, seed=9):
    rng = np.random.default_rng(seed)
    y = x.copy()
    n = int(0.004 * SR)
    burst = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.0008 * SR))
    sos = signal.butter(4, 2000, btype="highpass", fs=SR, output="sos")
    burst = signal.sosfilt(sos, burst)
    for s in np.arange(0, len(x) - n, SR / rate).astype(int):
        y[s:s + n] += amp * burst
    return y


def band_gain(x, lo, hi, db):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X[(f >= lo) & (f < hi)] *= 10 ** (db / 20)
    return np.fft.irfft(X, n=len(x))


def kinds(ev):
    return [c["kind"] for c in ev["claims"]]


def test_unchanged_machine_makes_no_claims():
    for s in (3, 4, 5):
        ev = V.evidence(baseline(), machine(seed=s), SR)
        assert ev["abstain"] is None
        assert ev["claims"] == [], ev["claims"]
        assert ev["sentence"].startswith("Within this machine's own normal")


def test_new_tone_is_found_at_its_frequency():
    ev = V.evidence(baseline(), add_tone(machine(seed=3), 1240.0), SR)
    tones = [c for c in ev["claims"] if c["kind"] == "new_tone"]
    assert tones and abs(tones[0]["hz"] - 1240.0) <= 5.0, ev["claims"]


def test_periodic_impacts_are_found_at_their_rate():
    ev = V.evidence(baseline(), add_impacts(machine(seed=3), 13.0), SR)
    imp = [c for c in ev["claims"] if c["kind"] == "periodic_impulse"]
    assert imp and abs(imp[0]["rate_hz"] - 13.0) / 13.0 <= 0.05, ev["claims"]


def test_band_gain_is_found_in_its_band():
    ev = V.evidence(baseline(), band_gain(machine(seed=3), 1800, 2300, 10.0), SR)
    bands = [c for c in ev["claims"] if c["kind"] == "band_delta"]
    assert bands, ev["claims"]
    lo, hi = bands[0]["band_hz"]
    assert hi > 1800 and lo < 2300 and bands[0]["delta_db"] > 0


def test_pure_gain_is_a_level_claim_and_no_band_claim():
    ev = V.evidence(baseline(), machine(seed=3) * 10 ** (8 / 20), SR)
    assert "level_delta" in kinds(ev), ev["claims"]
    assert "band_delta" not in kinds(ev), ev["claims"]


def test_speed_change_abstains_as_state_mismatch():
    ev = V.evidence(baseline(), machine(seed=3, speed=1.06), SR)
    assert ev["abstain"] and "operating state" in ev["abstain"]
    assert kinds(ev) == ["speed_shift"]


def test_quiet_and_short_recordings_abstain():
    assert "too quiet" in V.evidence(baseline(), machine(seed=3) * 1e-4, SR)["abstain"]
    assert "at least" in V.evidence(baseline(), machine(seconds=2.0, seed=3), SR)["abstain"]
    assert "distorted" in V.evidence(baseline(), np.clip(machine(seed=3) * 200, -1, 1), SR)["abstain"]


def test_verify_rewards_true_claims_and_penalises_wrong_ones():
    cur = add_tone(machine(seed=3), 1240.0)
    good = [{"kind": "new_tone", "hz": 1240.0}]
    wrong_hz = [{"kind": "new_tone", "hz": 3100.0}]
    invented = [{"kind": "component", "name": "bearing"}]
    g = V.verify_claims(good, baseline(), cur, SR)
    assert g["precision"] == 1.0 and 0 < g["reward"] <= 1.0   # true, though it may not cover every measured change
    assert V.verify_claims(wrong_hz, baseline(), cur, SR)["reward"] == -1.0
    inv = V.verify_claims(invented, baseline(), cur, SR)
    assert inv["verdicts"][0]["verdict"] == "unverifiable" and inv["reward"] < 0


def test_claims_on_an_unchanged_machine_are_penalised():
    r = V.verify_claims([{"kind": "periodic_impulse", "rate_hz": 13.0}], baseline(), machine(seed=3), SR)
    assert r["reward"] == -1.0


def test_abstaining_when_audio_is_unusable_is_rewarded():
    r = V.verify_claims([], baseline(), machine(seed=3) * 1e-4, SR, abstained=True)
    assert r["reward"] == 1.0
    r = V.verify_claims([{"kind": "new_tone", "hz": 1240.0}], baseline(), machine(seed=3) * 1e-4, SR)
    assert r["reward"] == -1.0


def test_audio_swap_drops_the_reward():
    cur = add_impacts(add_tone(machine(seed=3), 1240.0), 13.0)
    r = V.swap_check(baseline(), cur, machine(seed=6), SR)
    assert r["claims"] >= 2
    assert r["reward_original"] == 1.0
    assert r["reward_swapped"] <= -0.5


def test_evidence_is_deterministic():
    cur = add_tone(machine(seed=3), 1240.0)
    a, b = V.evidence(baseline(), cur, SR), V.evidence(baseline(), cur, SR)
    assert a == b


# ---------------------------------------------------------------- regressions from the adversarial review

def test_fast_impacts_read_at_their_rate_not_a_subharmonic():
    for rate in (63.0, 85.0, 95.0):
        ev = V.evidence(baseline(), add_impacts(machine(seed=3), rate), SR)
        imp = [c for c in ev["claims"] if c["kind"] == "periodic_impulse"]
        assert imp and abs(imp[0]["rate_hz"] / rate - 1) <= 0.05, (rate, ev["claims"])


def test_one_loud_band_rising_does_not_make_other_bands_fall():
    cur = machine(seed=5) + 0.06 * np.sin(2 * np.pi * 150 * np.arange(10 * SR) / SR)
    ev = V.evidence(baseline(), cur, SR)
    falls = [c for c in ev["claims"] if c["kind"] == "band_delta" and c["delta_db"] < 0]
    assert not falls, ev["claims"]


def test_same_sound_gives_same_claims_at_16_44_and_48_khz():
    base = baseline()
    cur = add_tone(machine(seed=3), 1240.0)
    ref = sorted(kinds(V.evidence(base, cur, SR)))
    for sr in (44100, 48000):
        b2 = [V.to_rate(x, SR, sr) for x in base]
        ev = V.evidence(b2, V.to_rate(cur, SR, sr), sr)
        got = kinds(ev)
        core = {"new_tone", "band_delta"}
        assert core <= set(got) and core <= set(ref), (sr, got, ref)
        # timbre readings agree within 5 percent; a claim sitting on its line may differ across rates
        c0 = V.evidence(base, cur, SR)["measurements"]["centroid"]["cur"]
        assert abs(ev["measurements"]["centroid"]["cur"] / c0 - 1) <= 0.05
        gain = V.evidence(b2, V.to_rate(machine(seed=3) * 2.0, SR, sr), sr)
        assert "band_delta" not in kinds(gain), (sr, gain["claims"])


def test_evidence_claims_always_score_full_reward():
    for cur in (add_tone(machine(seed=3), 1240.0), add_impacts(machine(seed=4), 13.0),
                band_gain(machine(seed=5), 1800, 2300, 10.0), machine(seed=6) * 2.5):
        ev = V.evidence(baseline(), cur, SR)
        assert ev["claims"]
        assert V.verify_claims(V.strip(ev["claims"]), baseline(), cur, SR)["reward"] == 1.0


def test_malformed_claims_score_minus_one_and_never_crash():
    cur = add_tone(machine(seed=3), 1240.0)
    for bad in ([{"kind": "new_tone"}], [{"kind": "level_delta", "delta_db": float("inf")}],
                [{"kind": "band_delta", "band_hz": [0, 1e9], "delta_db": 6.0}], ["oops"],
                [{"kind": "periodic_impulse", "rate_hz": 0}], [{"kind": "level_delta", "delta_db": True}]):
        assert V.verify_claims(bad, baseline(), cur, SR)["reward"] == -1.0, bad


def test_duplicates_and_padding_do_not_pay():
    cur = add_tone(machine(seed=3), 1240.0)
    one = V.verify_claims([{"kind": "new_tone", "hz": 1240.0}], baseline(), cur, SR)["reward"]
    dup = V.verify_claims([{"kind": "new_tone", "hz": 1240.0}] * 4, baseline(), cur, SR)["reward"]
    assert dup < one


def test_speed_shift_abstention_is_rewarded():
    cur = machine(seed=3, speed=1.06)
    assert V.verify_claims([], baseline(), cur, SR, abstained=True)["reward"] == 1.0
    ev = V.evidence(baseline(), cur, SR)
    assert V.verify_claims(V.strip(ev["claims"]), baseline(), cur, SR)["reward"] == 1.0
    assert V.verify_claims([{"kind": "new_tone", "hz": 1240.0}], baseline(), cur, SR)["reward"] == -1.0


def test_abstaining_while_claiming_is_a_contradiction():
    r = V.verify_claims([{"kind": "new_tone", "hz": 1240.0}], baseline(), machine(seed=3) * 1e-4, SR, abstained=True)
    assert r["reward"] == -1.0


def test_invalid_and_odd_inputs_are_handled():
    bad = machine(seed=3)
    bad[100] = np.nan
    assert "invalid samples" in V.evidence(baseline(), bad, SR)["abstain"]
    stereo = np.stack([machine(seed=3), machine(seed=3)], axis=1)
    assert V.evidence(baseline(), stereo, SR)["abstain"] is None
    pcm = (machine(seed=3) * 20000).astype(np.int16)
    assert V.evidence(baseline(), pcm, SR)["abstain"] is None
    short = [machine(seconds=1.5, seed=s) for s in range(3)]
    assert "baseline" in V.evidence(short, machine(seed=3), SR)["abstain"]


def test_loo_calibration_learns_the_machine_wander():
    base = [machine(seed=s) for s in range(10, 16)]
    b = V.enrol(base, SR)
    assert b.loo, "six clips should calibrate"
    ev = V.evidence(b, machine(seed=20), SR)
    assert ev["baseline"]["calibrated"] and ev["claims"] == []
    ev = V.evidence(b, add_tone(machine(seed=20), 2100.0), SR)
    assert "new_tone" in kinds(ev)


# ---------------------------------------------------------------- regressions from the second review

def test_tone_claims_outside_the_read_band_are_unsupported():
    for hz, amp in ((7800.0, 0.003), (20.0, 0.02)):
        cur = add_tone(machine(seed=3), hz, amp)
        assert V.verify_claims([{"kind": "new_tone", "hz": hz}], baseline(), cur, SR)["reward"] == -1.0


def test_tones_above_8khz_at_48khz_do_not_alias_into_claims():
    b48 = [V.to_rate(x, SR, 48000) for x in baseline()]
    t = np.arange(10 * 48000) / 48000
    for hz in (8400.0, 8600.0, 9000.0):
        cur = V.to_rate(machine(seed=3), SR, 48000) + 0.01 * np.sin(2 * np.pi * hz * t)
        ev = V.evidence(b48, cur, 48000)
        assert "new_tone" not in kinds(ev), (hz, ev["claims"])
        assert V.verify_claims([{"kind": "new_tone", "hz": 16000 - hz}], b48, cur, 48000)["reward"] < 0


def test_recordings_below_16khz_are_refused():
    b8 = [V.to_rate(x, SR, 8000) for x in baseline()]
    ev = V.evidence(b8, V.to_rate(add_tone(machine(seed=3), 1500.0), SR, 8000), 8000)
    assert ev["abstain"] and "16 kHz" in ev["abstain"]


def test_near_duplicate_tone_claims_do_not_pay():
    cur = add_tone(machine(seed=3), 3000.0, 0.002)
    honest = V.verify_claims([{"kind": "new_tone", "hz": 3000.0}, {"kind": "periodic_impulse", "rate_hz": 10.0}], baseline(), cur, SR)
    padded = V.verify_claims([{"kind": "new_tone", "hz": h} for h in (3000.0, 2939.5, 3061.5)] +
                             [{"kind": "periodic_impulse", "rate_hz": 10.0}], baseline(), cur, SR)
    assert padded["reward"] <= honest["reward"]


def test_speed_gate_is_all_or_nothing():
    cur = machine(seed=3, speed=1.06)
    ev = V.evidence(baseline(), cur, SR)
    sp = V.strip(ev["claims"])
    assert V.verify_claims(sp * 20 + [{"kind": "new_tone", "hz": 1240.0}], baseline(), cur, SR)["reward"] == -1.0
    assert V.verify_claims(sp * 2, baseline(), cur, SR)["reward"] == -1.0


def test_extra_fields_and_free_text_are_malformed():
    cur = add_tone(machine(seed=3), 1240.0, 0.002)
    bare = V.verify_claims([{"kind": "new_tone", "hz": 1240.0}], baseline(), cur, SR)["reward"]
    loaded = V.verify_claims([{"kind": "new_tone", "hz": 1240.0, "cause": "bearing fault", "text": "stop now"}], baseline(), cur, SR)
    assert loaded["reward"] < bare and loaded["verdicts"][0]["verdict"] == "unsupported"


def test_stacked_clips_are_rejected_and_lists_work():
    base = [machine(seed=s) for s in (1, 2, 3)]
    try:
        V.evidence(np.stack(base), machine(seed=4), SR)
        raise AssertionError("a stacked (clips, samples) array must be rejected")
    except ValueError:
        pass
    assert V.evidence(base, machine(seed=4), SR)["claims"] == []


def test_a_pause_in_the_current_clip_abstains_or_stays_quiet():
    cur = machine(seed=50)
    cur[SR: 5 * SR] = 0.0
    ev = V.evidence(baseline(), cur, SR)
    assert ev["abstain"] and "stopped" in ev["abstain"]
    cur = machine(seed=50)
    cur[SR: int(2.5 * SR)] = 0.0
    assert V.evidence(baseline(), cur, SR)["claims"] == []


def test_measured_clip_as_current_and_json_safety():
    import json
    cur = V.measure_one(add_tone(machine(seed=3), 1240.0))
    assert "new_tone" in kinds(V.evidence(baseline(), cur, SR))
    ev = V.evidence(baseline(), machine(seed=3) * 1e170, SR)
    assert ev["abstain"]
    json.dumps(ev, allow_nan=False)


def test_fast_impacts_are_not_also_called_tones():
    for rate in (40.0, 63.0, 95.0):
        ev = V.evidence(baseline(), add_impacts(machine(seed=3), rate), SR)
        assert "periodic_impulse" in kinds(ev) and "new_tone" not in kinds(ev), (rate, ev["claims"])


def test_sidebands_beside_a_standing_tone_are_new_and_a_drifted_tone_is_not():
    t = np.arange(10 * SR) / SR
    base = [machine(seed=s) + 0.01 * np.sin(2 * np.pi * 5000 * t) for s in (1, 2, 4)]
    side = machine(seed=3) + 0.01 * np.sin(2 * np.pi * 5000 * t) + 0.004 * np.sin(2 * np.pi * 5040 * t)
    ev = V.evidence(base, side, SR)
    assert any(c["kind"] == "new_tone" and abs(c["hz"] - 5040) <= 5 for c in ev["claims"]), ev["claims"]
    drift = machine(seed=3) + 0.01 * np.sin(2 * np.pi * 5030 * t)
    ev = V.evidence(base, drift, SR)
    assert not {"new_tone", "lost_tone"} & set(kinds(ev)), ev["claims"]
