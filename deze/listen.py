"""Deze-1 v0: compare one recording of a machine with its healthy recordings, and print what changed.

  python listen.py --baseline healthy1.wav healthy2.wav healthy3.wav healthy4.wav healthy5.wav healthy6.wav --current today.wav

Weights come from huggingface.co/rairo/deze-1-v0. The frozen ear, EfficientAT mn10, comes from its own GitHub release.
The features and the decoding are the functions of deze_v0.py, the script that trained and tested the model. Runs on CPU.
The model names changes. It names no cause. It is often wrong: read the model card.
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.environ.get("DEZE_TMP") or os.path.join(os.path.expanduser("~"), ".cache", "deze-1-v0")
os.environ.update(DEZE_RUN="listen", DEZE_TMP=CACHE)
import numpy as np, torch
import deze_v0 as K

REPO = "rairo/deze-1-v0"
TOK = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
# name: (folder in the repo, kind in deze_v0.build, {weight file: SHA-256})
MODELS = {
    "hearing": ("", "hearing", {"model.safetensors": "79fda05f1721327ea7e3a3047afec4348075bd87078f28927cc353c18b803350",
                                "audio_maps.pt": "697513f6070c57266215a8d2c6a48193f83d02de567d05983a64446d60ddb565"}),
    "blind": ("blind", "blind", {"model.safetensors": "b010ba46553ca09bb53141b3a536b00074c14ed00fcb5f184fd1102bb3be7c07",
                                 "audio_maps.pt": "51d03afc592694be8ef5e764cca7982c2a793a7a51f6c642af7647b4098125ba"}),
    "nolang": ("nolang", "nolang", {"nolang.pt": "348b420af9e09c1eed22e9bb84b3413acb3b51c516623234dd38b0cdc48d39de"}),
    "rl_arm_a": ("rl_arm_a", "hearing", {"model.safetensors": "ed28baef721fbe5e125e0857f4074c95ca3e2fdfbef0a8f05273ae3645c63235", "audio_maps.pt": "c8f34482554869e87d31a28ba47848c11e887dd72c99fdd89ed217f34dd40ef5"}),
    "rl_arm_b": ("rl_arm_b", "hearing", {"model.safetensors": "51a238416e88e07132031c9e30f05a05ca881c8165551104aa570904cb7caea8", "audio_maps.pt": "a00ff2799e5fc92acdd9176d1e7c3c32b0792fa113a1d959b68646d629591a71"}),
}


def read_wav(path):
    """First channel, first 10 s, 16 kHz, in [-1, 1]. A 16 kHz 16-bit file gives exactly the samples the training script reads."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x[:, 0]
    if sr < K.core.SR: raise SystemExit(f"{path}: recorded at {sr} Hz. The model needs 16,000 Hz or more.")
    if sr > K.core.SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, K.core.SR); x = resample_poly(x, K.core.SR // g, sr // g)
    if len(x) < K.core.N: raise SystemExit(f"{path}: {len(x) / K.core.SR:.1f} s long. The model needs 10 s.")
    x = x[:K.core.N]
    if not np.isfinite(x).all() or x.std() < 1e-5: raise SystemExit(f"{path}: silent or broken.")
    return x


class Ear(K.Ear):
    """The original ear. Only the place a healthy clip is read from differs: an array in memory, not a row of the training file."""
    def fetch(s, clips): return torch.from_numpy(np.stack(clips).astype(np.float32)).to(s.dev)


def views(ear, baseline, current):
    """The four streams of one pair. The phone curve is flat: training drew it at random around flat."""
    k = len(baseline)
    return ear.batch(dict(base=baseline, cur=torch.from_numpy(current.astype(np.float32))[None], k=[k], kb=torch.zeros(k, K.KNOTS + 1), kc=torch.zeros(1, K.KNOTS + 1)))


def load(name, dev, root=None):
    """Fetch, check the hashes, then build with the training script's own loader."""
    sub, kind, want = MODELS[name]
    if root is None:
        from huggingface_hub import snapshot_download
        files = list(want) + ([] if kind == "nolang" else TOK)
        root = snapshot_download(REPO, allow_patterns=[f"{sub}/{f}" if sub else f for f in files])
    d = os.path.join(root, sub) if sub else root
    for f, h in want.items():
        if K.sha(os.path.join(d, f)) != h: raise SystemExit(f"{os.path.join(d, f)} is not the published file")
    m = K.build(kind, dev, d).eval()
    if kind != "nolang":
        base = (1 / float(m.lm.model.rotary_emb.inv_freq[1])) ** (m.lm.config.head_dim / 2)
        if abs(base / 100000 - 1) > .01: raise SystemExit(f"this transformers version read the rotary base as {base:.0f}, not 100000. Use the config.json of the repo.")
    return m


@torch.no_grad()
def answer(m, V):
    """Greedy claims, as in the sealed test before any speaking bar, then the model's own sentence and its first-word odds."""
    raw = K.greedy(m, V, 1)[0]; LP = K.answers(m, V, 1)[0][0]; said = None
    line = None if raw is None else K.core.say([{**c, "v": c["v"] or 0, "g": c["g"] or 0} for c in raw])
    if isinstance(m, K.Speaker):
        with K.amp(m.dev): t = m.generate(None if m.blind else V, 1, 110, claims_only=False)[0].tolist()
        line, _, said = (q.strip() for q in m.text.tok.decode([a for a in t if a != m.text.eot]).strip().partition("\n"))
    p = np.exp(LP - LP.max()); p /= p.sum()
    return dict(malformed=raw is None, claims=raw or [], line=line,
                sentence=said, odds={c: round(float(x), 4) for c, x in zip(K.CLASSES, p)})


def plain(c):
    """One claim in words, with its numbers as the model gave them."""
    way = c["d"]
    return {"tone": lambda: f"new tone near {c['v']:.0f} Hz", "knock": lambda: f"new knock, about {c['v']:.1f} per second", "band": lambda: f"sound near {c['v']:.0f} Hz {way} {c['g']:.0f} dB",
            "level": lambda: f"overall level {way} {c['g']:.0f} dB", "speed": lambda: f"speed {way} {c['g']:.1f} percent"}[c["k"]]()


def main(argv=None):
    a = argparse.ArgumentParser(description="Deze-1 v0: what changed in this machine's sound?")
    a.add_argument("--baseline", nargs="+", required=True, metavar="WAV", help="3 to 8 healthy recordings of the same machine, 10 s each")
    a.add_argument("--current", required=True, metavar="WAV", help="the new recording, 10 s")
    a.add_argument("--model", default="hearing", choices=list(MODELS), help="hearing is the sealed model. The others are controls and the two RL arms")
    a.add_argument("--weights", metavar="DIR", help="a local copy of the Hugging Face repo")
    a.add_argument("--device", default="cpu"); a.add_argument("--json", action="store_true", help="print JSON only")
    o = a.parse_args(argv)
    if not 3 <= len(o.baseline) <= 8: raise SystemExit("give 3 to 8 healthy recordings: the model was trained on that range and tested on 6")
    base, cur = [read_wav(p) for p in o.baseline], read_wav(o.current)
    os.makedirs(CACHE, exist_ok=True); dev = torch.device(o.device)
    r = dict(model=o.model, baseline=o.baseline, current=o.current, **answer(load(o.model, dev, o.weights), views(Ear(dev), base, cur)))
    if o.json: print(json.dumps(r, indent=1)); return r
    print(f"Deze-1 v0 ({o.model}), {len(base)} healthy recordings\ncurrent: {o.current}\n")
    if r["malformed"]: print("The model gave no readable claim.")
    elif not r["claims"]: print("claims: none")
    for c in r["claims"]: print("claim:", plain(c))
    if r["line"]: print("raw claim line:", r["line"])
    if r["sentence"]: print("model's sentence:", r["sentence"])
    print(f"share given to 'none' as the opening: {r['odds']['none']:.2f}\n\nA claim is a guess about the sound. It names no cause. In the sealed test the hearing model made a claim on 31% of healthy clips.")
    return r


if __name__ == "__main__": main()
