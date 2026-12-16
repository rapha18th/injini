"""Deze-1 v0 code tests. Synthetic audio only. No training data, no GPU.

  python -m pytest deze/tests
The feature tests need the mn10 weights: they use vendor_efficientat/resources if the file is there, else they download 19 MB from
EfficientAT's release. The last tests load the published weights and run only if DEZE_TEST_WEIGHTS points to a copy of the Hugging Face repo.
"""
import hashlib, json, os, sys

import numpy as np
import pytest

DEZE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_MN10 = os.path.join(DEZE, "..", "vendor_efficientat", "resources", "mn10_as_mAP_471.pt")
if os.path.exists(LOCAL_MN10): os.environ.setdefault("DEZE_MN10", LOCAL_MN10)
sys.path.insert(0, DEZE)
torch = pytest.importorskip("torch"); sf = pytest.importorskip("soundfile"); pytest.importorskip("transformers")
import listen                                             # noqa: E402
K = listen.K; core = K.core; CPU = torch.device("cpu")
RESULTS = lambda n: json.load(open(os.path.join(DEZE, "results", n), encoding="utf-8"))


def hum(seed):
    """Ten seconds of a made-up machine, as 16-bit samples."""
    g = np.random.default_rng(seed); t = np.arange(core.N) / core.SR
    x = sum(a * np.sin(2 * np.pi * f * t + g.uniform(0, 6)) for f, a in ((50, .05), (100, .04), (740, .01))) + .02 * g.standard_normal(core.N)
    return np.round(x * 32767).clip(-32768, 32767).astype(np.int16)


@pytest.fixture(scope="module")
def ear():
    os.makedirs(listen.CACHE, exist_ok=True)
    try: return listen.Ear(CPU)
    except SystemExit as e: pytest.skip(str(e))


@pytest.mark.parametrize("name,want", [
    ("deze_v0.py", "479f579458d71def5c0fc62c9123204d5f5d7197e5882b348690bccb7c938a60"),
    ("deze_v0_core.py", "1337f6d0a2c85518fbc8a90efe3e48ddddfa434dea92416d58ab1f337836630e"),
    ("deviations.md", "1e65702db0ecb615a64ea3a217353c23d1f6c76fb05e72462dfa332c3a6eff79")])
def test_frozen_files_match_the_published_hashes(name, want):
    assert hashlib.sha256(open(os.path.join(DEZE, name), "rb").read()).hexdigest() == want


def test_grammar_round_trip(): assert K.grammar_check() == 3300


def test_both_makers_add_what_they_say():
    x = hum(0) / 32768; f = np.fft.rfftfreq(core.N, 1 / core.SR); P = lambda y: np.abs(np.fft.rfft(y)) ** 2; near = (f > 1480) & (f < 1520)
    for kit in "AB":
        y = core.inject(x, [dict(k="tone", d="mid", v=1500., g=-10)], np.random.default_rng(1), kit); assert P(y)[near].sum() > 50 * P(x)[near].sum()
        y = core.inject(x, [dict(k="level", d="up", v=None, g=6.)], np.random.default_rng(1), kit); assert 20 * np.log10(y.std() / x.std()) == pytest.approx(6, abs=.01)


def test_the_speaking_bar_holds_ten_percent():
    g = np.random.default_rng(0); fa = []
    for _ in range(300): x = g.normal(size=599) + 20; fa.append(K.clears(x[99:], x[:99], np.ones(99)).mean())
    assert .08 < np.mean(fa) <= .105


def test_render_equals_the_reference_filter(ear):
    x = hum(1) / 32768; y = ear.render(torch.from_numpy(x[None].astype(np.float32)), torch.zeros(1, 7))[0][0].numpy(); z = core.finish(x)
    assert np.abs(y - z)[200:].max() / z.std() < 1e-3


def test_logmel_equals_efficientat(ear):
    pytest.importorskip("torchaudio")
    from models.preprocess import AugmentMelSTFT
    ref = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).eval(); x = torch.from_numpy(np.random.default_rng(0).normal(0, .05, (1, 288000)).astype(np.float32))
    with torch.no_grad(): assert (ear.logmel(x) - ref(x)).abs().max() < 1e-3


def test_listen_gives_the_training_scripts_own_features(ear, tmp_path):
    """The same clips, once as WAV files through listen.py and once as rows of an int16 file through deze_v0.Ear.batch. Equal to the last bit."""
    X = np.stack([hum(i) for i in range(7)]); np.save(tmp_path / "x.npy", X); paths = []
    for i, x in enumerate(X): p = str(tmp_path / f"{i}.wav"); sf.write(p, x, core.SR, subtype="PCM_16"); paths.append(p)
    wav = [listen.read_wav(p) for p in paths]; mine = listen.views(ear, wav[:6], wav[6])
    refs = [(str(tmp_path / "x.npy"), i) for i in range(7)]; own = K.Ear(CPU)
    want = own.batch(dict(base=refs[:6], cur=torch.from_numpy(K.edit(refs[6], "raw", [], 0, "B")[None]), k=[6], kb=torch.zeros(6, 7), kc=torch.zeros(1, 7)))
    assert {k: tuple(v.shape[1:]) for k, v in mine.items()} == K.Streams.DIM
    for k in want: assert torch.equal(mine[k], want[k]), k


def test_short_silent_and_slow_files_are_refused(tmp_path):
    for x, sr in ((hum(0)[:80000], 16000), (np.zeros(160000, np.int16), 16000), (hum(0), 8000)):
        p = str(tmp_path / "x.wav"); sf.write(p, x, sr, subtype="PCM_16")
        with pytest.raises(SystemExit): listen.read_wav(p)


def test_results_say_what_the_readme_says():
    r = RESULTS("sealed_results.json"); g = r["gates"]
    assert {k[:2]: v["passed"] for k, v in g.items()} == dict(G1=True, G2=False, G3=False, G4=True, G5=True, G6=False)
    assert round(g["G1 hears"]["f1"]["value"], 2) == .35 and round(g["G2 compares"]["drop"]["value"], 2) == .09 and round(g["G5 language earns its place"]["nolang"]["value"], 2) == .27
    assert round(np.mean([d["hearing"]["raw_false_claims_healthy"] for d in r["detail"].values()]), 2) == .31
    q = RESULTS("rl_dev.json")["G7 RL in bits"]; assert (q["false_arm_A"], q["false_arm_B"], q["passed"]) == (59, 40, True)
    for name in ("hearing", "blind", "nolang"): assert listen.MODELS[name][2] == r["weights_sha256"][name]


# ---------------------------------------------------------------------- with the published weights
W = os.environ.get("DEZE_TEST_WEIGHTS")
needs_weights = pytest.mark.skipif(not W, reason="set DEZE_TEST_WEIGHTS to a copy of the Hugging Face repo")


@needs_weights
def test_the_deaf_model_says_what_it_said_on_kaggle():
    """It hears nothing, so it gives one answer to every clip. The development run recorded it 4,568 times."""
    assert listen.answer(listen.load("blind", CPU, W), None)["line"] == "tone high 3000"


@needs_weights
def test_the_hearing_model_reads_its_audio(ear):
    m = listen.load("hearing", CPU, W); x = [hum(i) / 32768 for i in range(7)]; y = core.inject(x[6], [dict(k="level", d="up", v=None, g=10.)], np.random.default_rng(0), "B")
    a = listen.answer(m, listen.views(ear, x[:6], y)); assert not a["malformed"] and any(c["k"] == "level" and c["d"] == "up" for c in a["claims"])
