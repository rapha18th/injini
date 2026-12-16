"""Deze-1 v0, one script, six run modes: data, data_sealed, smoke, train, rl, eval. Two helpers: cpucheck (free code check) and devtest (repeats only the development battery).
Spec: BASELINE_SPEC.md (16 Dec 2026). Code licence: MIT. push.py turns this file into one private Kaggle kernel per run.
"""
import os, sys
RUN = os.environ.get("DEZE_RUN", "none")          # push.py rewrites this line
EMBED = None                                      # push.py rewrites this line: {file name: base64 of gzip}
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")       # asking "is there a GPU?" must not start CUDA before a fork
import base64, collections, csv, glob, gzip, hashlib, io, json, math, re, shutil, struct, time, traceback, wave, zipfile, zlib
import concurrent.futures as cf
import numpy as np

T0 = time.time()
KAGGLE = os.path.isdir("/kaggle/working")
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
OUT = os.environ.get("DEZE_OUT", "/kaggle/working" if KAGGLE else os.path.join(HERE, "local_out"))
TMP = os.environ.get("DEZE_TMP", "/tmp/deze" if KAGGLE else os.path.join(HERE, "local_tmp"))
INPUT = os.environ.get("DEZE_INPUT", "/kaggle/input")
HARD_STOP_H = {"data": 3.0, "data_sealed": 3.0, "cpucheck": 1.0, "smoke": 0.6, "train": 3.5, "devtest": 0.8, "rl": 2.0, "eval": 1.2}
SEED = 20261216
TYPES = ("fan", "pump", "slider", "valve")
SNRS = ("6", "0")
ROLE_OF_ID = {"00": "train", "02": "train", "04": "dev", "06": "sealed"}

def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
def sha(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""): h.update(b)
    return h.hexdigest()
def jdump(o, p):
    """Write JSON in one step, so a cut-off run never leaves half a file."""
    def d(v):
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, np.ndarray): return v.tolist()
        return str(v)
    with open(p + ".part", "w", encoding="utf-8") as f: json.dump(o, f, indent=1, default=d)
    os.replace(p + ".part", p)

def unpack_embed():
    """Put the embedded helper modules on disk and on the path. Locally the real files are used."""
    if EMBED:
        root = os.path.join(TMP, "lib")
        for n, b in EMBED.items():
            p = os.path.join(root, n); os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(gzip.decompress(base64.b64decode(b)))
        sys.path.insert(0, root); return root
    import push
    root = os.path.join(TMP, "lib"); push.write_lib(root); sys.path.insert(0, root); return root

# ====================================================================== data and data_sealed
PAT = re.compile(r"(6|0)_dB_(fan|pump|slider|valve)/(fan|pump|slider|valve)/id_(00|02|04|06)/(normal|abnormal)/(\d{8})\.wav")

def find_roots(base):
    """Folders named like 6_dB_fan, wherever Kaggle mounted them."""
    found, stack = {}, [(base, 0)]
    while stack:
        d, k = stack.pop()
        for e in sorted(os.scandir(d), key=lambda e: e.name):
            if not e.is_dir(): continue
            m = re.fullmatch(r"(6|0)_dB_(fan|pump|slider|valve)", e.name)
            if m:
                if e.name in found: raise SystemExit(f"two folders named {e.name}: {found[e.name]} and {e.path}")
                found[e.name] = e.path
            elif k < 5: stack.append((e.path, k + 1))
    return found

class _Range(io.RawIOBase):
    """A remote file read by byte range. Only the zip's index is ever read."""
    UA = {"User-Agent": "python-zip-index"}
    def __init__(s, u):
        import urllib.request as q
        s.q, s.u, s.p = q, u, 0
        s.n = int(q.urlopen(q.Request(u, headers={**s.UA, "Range": "bytes=0-0"}), timeout=60).headers["Content-Range"].split("/")[1])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else k
        if k == 0 or s.p >= s.n: return b""
        d = s.q.urlopen(s.q.Request(s.u, headers={**s.UA, "Range": f"bytes={s.p}-{min(s.n, s.p + k) - 1}"}), timeout=120).read(); s.p += len(d); return d

def zenodo_crcs(lib):
    """{'6_dB_fan/fan/id_00/normal/00000000.wav': crc}. The embedded copy was read from the same Zenodo index on 16 Dec 2026.
    The run reads the index again and stops if the two disagree. If Zenodo is down, the embedded copy stands, and the report says so."""
    emb = {k: v[0] for k, v in json.load(open(os.path.join(lib, "zenodo_crc.json"))).items()}
    live, note = {}, {}
    for s in SNRS:
        for ty in TYPES:
            for a in range(5):
                try:
                    z = zipfile.ZipFile(_Range(f"https://zenodo.org/api/records/3384388/files/{s}_dB_{ty}.zip/content"))
                    got = {f"{s}_dB_{ty}/{i.filename}": i.CRC for i in z.infolist() if i.filename.endswith(".wav")}
                    live.update(got); note[f"{s}_dB_{ty}"] = f"live, {len(got)} files"; break
                except Exception as e:
                    note[f"{s}_dB_{ty}"] = f"embedded copy used ({type(e).__name__})"; time.sleep(6 * (a + 1))
            log("zenodo index", s, ty, note[f"{s}_dB_{ty}"])
    bad = [k for k, v in live.items() if emb.get(k) != v]
    if bad: raise SystemExit(f"embedded CRC list disagrees with Zenodo on {len(bad)} files")
    return {**emb, **live}, note

def read_clip(path):
    raw = open(path, "rb").read()
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    with wave.open(io.BytesIO(raw)) as w:
        fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        if fmt != (8, 2, 16000, 160000): return crc, None, fmt
        x = np.frombuffer(w.readframes(160000), "<i2").reshape(-1, 8)[:, 0].copy()
    return crc, x, fmt

ROLES = dict(base=60, price=63, threshold=99, test=150, spare=28)

def run_data(sealed):
    lib = unpack_embed()
    ids = ("06",) if sealed else ("00", "02", "04")
    roots = find_roots(INPUT); log("roots", roots)
    want = [f"{s}_dB_{t}" for s in SNRS for t in TYPES]
    if sorted(roots) != sorted(want): raise SystemExit(f"missing folders: {set(want) - set(roots)}")
    crcs, note = zenodo_crcs(lib)
    rep = dict(run=RUN, zenodo_index=note, ids=ids, units={}, rejected_names=[], rejected_format=[], crc_mismatch=[], not_in_zenodo=[], checked=0)
    rows, files, n_listed = [], {}, 0
    ex = cf.ThreadPoolExecutor(16)
    for s in SNRS:
        for ti, ty in enumerate(TYPES):
            root = roots[f"{s}_dB_{ty}"]
            for mid in ids:
                key = f"{ty}_{mid}_{s}dB"; info = {}
                for si, state in enumerate(("normal", "abnormal")):
                    d = os.path.join(root, ty, f"id_{mid}", state); names = []
                    for e in os.scandir(d):
                        rel = f"{s}_dB_{ty}/{ty}/id_{mid}/{state}/{e.name}"
                        if PAT.fullmatch(rel): names.append(rel)
                        else: rep["rejected_names"].append(rel)
                    names.sort(); n_listed += len(names)
                    need = 400 if state == "normal" else min(100, len(names))
                    if state == "normal" and len(names) < 400: raise SystemExit(f"{key}: only {len(names)} normal clips")
                    g = np.random.default_rng([SEED, int(s), ti, int(mid), si]); order = [names[i] for i in g.permutation(len(names))]
                    fn = f"{key}_{state}.npy"
                    A = np.lib.format.open_memmap(os.path.join(OUT, fn), mode="w+", dtype=np.int16, shape=(need, 160000))
                    roles = [r for r, n in ROLES.items() for _ in range(n)] if ROLE_OF_ID[mid] != "train" else ["price"] * 63 + ["pair"] * 337
                    kept, pos = 0, 0
                    while kept < need and pos < len(order):
                        chunk = order[pos:pos + min(64, need - kept)]; pos += len(chunk)
                        for rel, (crc, x, fmt) in zip(chunk, ex.map(lambda r: read_clip(os.path.join(roots[r.split("/")[0]], *r.split("/")[1:])), chunk)):
                            rep["checked"] += 1
                            if rel not in crcs: rep["not_in_zenodo"].append(rel); continue
                            if crc != crcs[rel]: rep["crc_mismatch"].append(rel); continue
                            if x is None: rep["rejected_format"].append([rel, fmt]); continue
                            A[kept] = x
                            rows.append(dict(path=rel, crc32=f"{crc:08x}", machine=ty, id=mid, snr_db=int(s), state=state,
                                             role=roles[kept] if state == "normal" else "fault", file=fn, row=kept)); kept += 1
                        bad = len(rep["crc_mismatch"]) + len(rep["not_in_zenodo"])
                        if bad > max(5, .01 * 500 * len(ids) * 8): raise SystemExit(f"more than 1% of files differ from Zenodo: {bad}")
                    A.flush(); del A
                    if kept < need: raise SystemExit(f"{key} {state}: {kept} good clips, need {need}")
                    files[fn] = sha(os.path.join(OUT, fn)); info[state] = dict(available=len(names), kept=kept)
                rep["units"][key] = info; log(key, info, "mismatch", len(rep["crc_mismatch"]))
                jdump(rep, os.path.join(OUT, "crc_report.json"))
    p = os.path.join(OUT, "index.csv")
    with open(p, "w", newline="\n") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    dup = [k for k, n in collections.Counter(r["crc32"] for r in rows).items() if n > 1]
    rep.update(listed=n_listed, kept=len(rows), index_sha256=sha(p), array_sha256=files, duplicate_crc_in_pick=dup, sealed=sealed,
               share_bad=(len(rep["crc_mismatch"]) + len(rep["not_in_zenodo"])) / max(1, rep["checked"]), seconds=round(time.time() - T0), complete=True)
    if rep["share_bad"] > .01: raise SystemExit("more than 1% of files differ from Zenodo")
    if sealed: open(os.path.join(OUT, "SEALED_DO_NOT_OPEN.txt"), "w").write("Unit 06. Only the eval run may attach this output.\n")
    jdump(rep, os.path.join(OUT, "crc_report.json"))
    log("kept", len(rows), "rejected names", len(rep["rejected_names"]), "rejected format", len(rep["rejected_format"]), "mismatch", len(rep["crc_mismatch"]),
        "not in zenodo", len(rep["not_in_zenodo"]), "duplicates", len(dup)); log("index sha256", rep["index_sha256"])

# ====================================================================== everything below is for smoke, train, rl and eval
import copy
import torch, torch.nn as nn, torch.nn.functional as F
if RUN not in ("data", "data_sealed", "none"):
    LIB = unpack_embed(); sys.path.insert(0, os.path.join(LIB, "efficientat"))
    import deze_v0_core as core, deze_verify as dv
    CLASSES, KINDS = core.CLASSES, core.KINDS
no_grad = torch.no_grad()

PROMPT, NL = " Changes:", "\n"
LM_ID, LM_REV = "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MN10_URL = "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt"
MN10_SHA = "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e"
NTOK = 61
CFG = dict(batch=32, frozen=1500, joint=4500, warmup=300, dev_pairs=400, dev_every=500, ckpt_s=900, lr_map=1e-3, lr_map_joint=3e-4, lr_lm=1e-4,
           workers=2, steps_floor=2500, train_budget_h=2.8)

class Guard:
    """Stops work 12 minutes before the hard stop (or at DEZE_LIMIT_S), so a run saves and exits with code 0."""
    def __init__(s, end): s.end = end
    def left(s): return s.end - (time.time() - T0)
    def out(s): return s.left() <= 0
GUARD = Guard(float(os.environ.get("DEZE_LIMIT_S", HARD_STOP_H.get(RUN, 1.0) * 3600 - 720)))

def walk_for(name, base=None, depth=7):
    out, stack = [], [(base or INPUT, 0)]
    while stack:
        d, k = stack.pop()
        if not os.path.isdir(d): continue
        for e in sorted(os.scandir(d), key=lambda e: e.name):
            if e.is_dir():
                if k < depth: stack.append((e.path, k + 1))
            elif e.name == name: out.append(e.path)
    return sorted(out)

# ---------------------------------------------------------------------- data access
class Data:
    """Clips by (machine, id, snr, role). Roles: pair, price (train units), base, price, threshold, test, spare, fault."""
    def __init__(s, sealed_ok=False):
        if walk_for("SEALED_DO_NOT_OPEN.txt") and not sealed_ok: raise SystemExit("SEAL: the sealed data is attached to a run that may not see it")
        s.rows, s.names, s.sha = collections.defaultdict(list), collections.defaultdict(list), {}
        for p in walk_for("index.csv"):
            d = os.path.dirname(p); rep = json.load(open(os.path.join(d, "crc_report.json")))
            if not rep.get("complete") or rep["index_sha256"] != sha(p): raise SystemExit(f"data index broken in {d}")
            s.sha["sealed" if rep["sealed"] else "data"] = rep["index_sha256"]
            for r in csv.DictReader(open(p)):
                if r["id"] == "06" and not sealed_ok: raise SystemExit("SEAL: unit 06 found outside eval")
                s.rows[r["machine"], r["id"], r["snr_db"], r["role"]].append((os.path.join(d, r["file"]), int(r["row"]))); s.names[r["machine"], r["id"], r["snr_db"], r["role"]].append(r["path"].split("/")[-1])
        if not s.rows: raise SystemExit(f"no data index under {INPUT}")
        s.dropped = {}                                          # the two noise levels share clip numbers, so a clip reserved at one level must not be trained on (or pick a checkpoint) at the other
        for a, b in (("pair", "price"), ("spare", "test")):
            for k in [k for k in s.rows if k[3] == a and ROLE_OF_ID[k[1]] != "sealed"]:
                o = s.names[(*k[:2], "0" if k[2] == "6" else "6", b)]; q = [r for r, n in zip(s.rows[k], s.names[k]) if n not in o]; s.dropped["_".join(k)] = len(s.rows[k]) - len(q); s.rows[k] = q
    def units(s, kind): return sorted({k[:2] for k in s.rows if ROLE_OF_ID[k[1]] == kind}, key=lambda u: (u[1], TYPES.index(u[0])))

_MM = {}
def raw_at(ref):
    f, r = ref
    if f not in _MM: _MM[f] = np.load(f, mmap_mode="r")
    return np.asarray(_MM[f][r])
def clip_at(ref): return raw_at(ref).astype(np.float64) / 32768              # 160,000 samples in [-1, 1]

# ---------------------------------------------------------------------- text
WORDS = {
 "none": ["Nothing has changed since the healthy recordings.", "It sounds like its healthy self.", "No change stands out.", "Today's sound matches the healthy takes.",
          "I hear the same machine as before.", "There is nothing new to report.", "The sound sits where it normally sits.", "No difference from the healthy baseline.",
          "All quiet: the sound is as it was.", "The machine sounds as it did when healthy."],
 "tone": ["there is a new steady tone near {v} Hz", "a whine near {v} Hz has appeared", "a hum at about {v} Hz was not there before", "a clear note sits at about {v} Hz",
          "a new pitch stands out near {v} Hz", "something now sings at about {v} Hz", "a steady note near {v} Hz is new", "I hear an added tone close to {v} Hz",
          "a thin tone near {v} Hz has joined the sound", "a constant pitch of about {v} Hz has come in"],
 "knock": ["there is a new knock about {v} times a second", "a repeated tap comes about {v} times a second", "sharp clicks now come at about {v} per second", "something ticks about {v} times each second",
           "a regular impact repeats about {v} times a second", "a steady rattle beats about {v} times a second", "short hits repeat at about {v} per second", "I hear knocking at about {v} per second",
           "a pulse of clicks runs at about {v} per second", "a new tapping keeps time at about {v} per second"],
 "band": ["the sound around {v} Hz is {g} dB {d:louder|quieter}", "the region near {v} Hz went {d:up|down} by about {g} dB", "energy near {v} Hz {d:rose|fell} by about {g} dB", "the part near {v} Hz is {d:stronger|weaker} by {g} dB",
          "around {v} Hz it is about {g} dB {d:louder|softer}", "the band at {v} Hz {d:gained|lost} about {g} dB", "near {v} Hz the sound {d:grew|shrank} by {g} dB", "one region, near {v} Hz, moved {d:up|down} {g} dB",
          "the tone colour shifted: {v} Hz is {g} dB {d:higher|lower}", "there is {d:more|less} sound near {v} Hz, by about {g} dB"],
 "level": ["the whole machine is about {g} dB {d:louder|quieter}", "overall loudness went {d:up|down} by about {g} dB", "everything is {g} dB {d:louder|softer}", "the total level {d:rose|fell} by about {g} dB",
           "it runs {d:louder|quieter} by about {g} dB", "the sound as a whole {d:grew|dropped} by {g} dB", "the volume is {d:up|down} about {g} dB", "all of it is about {g} dB {d:stronger|weaker}",
           "the full sound moved {d:up|down} {g} dB", "compared with healthy it is {g} dB {d:louder|quieter}"],
 "speed": ["it runs about {g} percent {d:faster|slower}", "the speed is {d:up|down} by about {g} percent", "every pitch moved {d:up|down} by about {g} percent", "the machine turns about {g} percent {d:faster|slower}",
           "its pace {d:rose|fell} by about {g} percent", "the whole sound shifted {d:up|down} by {g} percent", "it is spinning {g} percent {d:quicker|slower}", "the running speed {d:rose|dropped} about {g} percent",
           "it has {d:sped up|slowed down} by about {g} percent", "the rhythm and pitch are {g} percent {d:higher|lower}"]}

def sentence(ch, rng):
    """One plain templated English sentence. It says what changed and never why."""
    if not ch: return WORDS["none"][rng.integers(10)]
    out = []
    for c in sorted(ch, key=lambda c: KINDS.index(c["k"])):
        t = re.sub(r"\{d:([^|}]*)\|([^}]*)\}", lambda m: m.group(1 if c["d"] == "up" else 2), WORDS[c["k"]][rng.integers(10)])
        v = "" if c["v"] is None else f"{c['v']:.1f}" if c["k"] == "knock" else f"{c['v']:.0f}"
        g = f"{c['g']:.1f}" if c["k"] == "speed" else f"{c['g']:.0f}"
        out.append(t.replace("{v}", v).replace("{g}", g))
    s = out[0] if len(out) == 1 else ", ".join(out[:-1]) + ", and " + out[-1]
    return s[0].upper() + s[1:] + "."

class Text:
    """Token ids. The claim line and the sentence are tokenised apart, so every boundary is exact."""
    def __init__(s, tok):
        s.tok = tok; s.e = lambda t: tok(t, add_special_tokens=False)["input_ids"]
        s.prompt, nl, s.eot = s.e(PROMPT), s.e(NL), tok.convert_tokens_to_ids("<|endoftext|>")
        assert len(nl) == 1 and s.eot is not None and s.eot != tok.unk_token_id or s.eot == 0
        s.nl = nl[0]; s.open = [s.e(" " + c) for c in CLASSES]; s.semi = s.e(";")[0]; assert len(s.e(";")) == 1
    def target(s, ch, rng):
        a = s.e(" " + core.say(ch)) + [s.nl]; b = s.e(sentence(ch, rng)) + [s.eot]
        return a + b, [1.0] * len(a) + [.2] * len(b)
    def check_openings(s):
        """Distinct, no opening starts another, and each claim's own tokens start with its opening."""
        o = s.open; clash = [(CLASSES[i], CLASSES[j]) for i in range(12) for j in range(12) if i != j and o[i] == o[j][:len(o[i])]]
        rng = np.random.default_rng(0); cut = set()
        for i, c in enumerate(CLASSES[1:], 1):
            for _ in range(50):
                if s.e(" " + core.say([core.draw(c, rng)]))[:len(o[i])] != o[i]: cut.add(c)
        return dict(distinct=len({tuple(x) for x in o}) == 12, clash=clash, not_prefix=sorted(cut), openings={c: s.tok.convert_ids_to_tokens(x) for c, x in zip(CLASSES, o)})

# ---------------------------------------------------------------------- pairs
KNOTS = 6
def phone(rng): return np.append(np.clip(rng.normal(0, 2, KNOTS), -4, 4), rng.uniform(-3, 3))          # six knots in dB, then overall gain
def jitter(rng): return np.append(rng.normal(0, .5, KNOTS), rng.uniform(-1, 1))
def draw_changes(rng, n):
    """n changes of different kinds, each with its strength in [0, 1]. Kinds are equally likely, then the classes of that kind."""
    out, us = [], []
    for k in rng.choice(5, n, replace=False):
        cl = [c for c in CLASSES[1:] if c.startswith(KINDS[k])]; u = float(rng.uniform())
        out.append(core.draw(cl[rng.integers(len(cl))], rng, u)); us.append(u)
    return out, us

def am(x, rng):
    """The held-out change: amplitude modulation, 2 to 12 Hz, depth 20 to 80%. Never trained."""
    t = np.arange(len(x)) / core.SR; f, d = rng.uniform(2, 12), rng.uniform(.2, .8)
    return x * (1 + d * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)))

def speed_a(x, c):
    """Maker A's speed change, read from a 4x oversampled copy. core.inject reads between the raw samples, which cuts the treble by 2 to 4 dB and marks every speed change."""
    n = len(x); X = np.fft.rfft(x); X[-1] = 0; y = np.fft.irfft(X, 4 * n) * 4; r = 1 + (1 if c["d"] == "up" else -1) * c["g"] / 100
    return np.interp(np.arange(n) * r % (n - 1) * 4, np.arange(4 * n), y)
def sham_b(x):
    """Maker B's own round trip with no change: resampled up 3 percent and back. Reported only, never trained, not in F1."""
    from scipy import signal
    return np.resize(signal.resample_poly(signal.resample_poly(x, 1000, 1030), 1030, 1000), len(x))

def edit(ref, op, ch, seed, kit):
    """The current clip before the phone curve. op: raw, sham, sham_b, change, am."""
    x = clip_at(ref)
    if op == "sham": x = core.sham(x, kit)
    elif op == "sham_b": x = sham_b(x)
    elif op == "am": x = am(x, np.random.default_rng(seed))
    elif op == "change":
        if kit == "A":                                          # speed comes first in inject() and draws no random number, so this changes nothing else
            for c in ch: x = speed_a(x, c) if c["k"] == "speed" else x
            ch = [c for c in ch if c["k"] != "speed"]
        x = core.inject(x, ch, np.random.default_rng(seed), kit)
    return np.asarray(x, np.float32)

class Pairs:
    """Batch number i is a pure function of the seed, so every model sees the same pairs."""
    def __init__(s, units, rows, text, batch, stream, kit="A", cur_role="pair", base_role="pair", six=False, audio=True):
        s.units, s.rows, s.text, s.batch, s.stream, s.kit, s.cur, s.base, s.six, s.audio = units, rows, text, batch, stream, kit, cur_role, base_role, six, audio
    def __len__(s): return 10 ** 9
    def one(s, i, j):
        rng = np.random.default_rng([SEED, s.stream, i, j])
        u = s.units[rng.integers(len(s.units))]; snr = SNRS[rng.integers(2)]
        B, C = s.rows[(*u, snr, s.base)], s.rows[(*u, snr, s.cur)]; k = 6 if s.six else int(rng.integers(3, 9)); q = rng.permutation(len(B))
        bi = [B[a] for a in q[:k]]; ci = C[q[k]] if s.base == s.cur else C[rng.integers(len(C))]
        if rng.uniform() < .35: ch, op = [], "sham" if rng.uniform() < .4 else "raw"
        else: ch, op = draw_changes(rng, int(rng.choice([1, 2, 3], p=[.6, .3, .1])))[0], "change"
        pb = phone(rng); pc = pb if rng.uniform() < .5 else phone(rng)
        kn = [pb + jitter(rng) for _ in range(k)] + [pc + jitter(rng)]; ids, w = s.text.target(ch, rng)
        return dict(unit=(*u, snr), truth=ch, op=op, base=bi, cur=ci, knots=kn, ids=ids, w=w, moved=pc is not pb, seed=[SEED, s.stream, i, j, 9])
    def __getitem__(s, i):
        P = [s.one(i, j) for j in range(s.batch)]; L = max(len(p["ids"]) for p in P)
        o = dict(step=i, **{k: [p[k] for p in P] for k in ("truth", "unit", "op", "moved")})
        o["ids"] = torch.tensor([p["ids"] + [-1] * (L - len(p["ids"])) for p in P]); o["w"] = torch.tensor([p["w"] + [0.] * (L - len(p["w"])) for p in P])
        if s.audio:
            o["cur"] = torch.from_numpy(np.stack([edit(p["cur"], p["op"], p["truth"], p["seed"], s.kit) for p in P]))
            o["base"] = [b for p in P for b in p["base"]]; o["k"] = [len(p["base"]) for p in P]
            o["kb"] = torch.tensor(np.array([q for p in P for q in p["knots"][:-1]]), dtype=torch.float32); o["kc"] = torch.tensor(np.array([p["knots"][-1] for p in P]), dtype=torch.float32)
        return o

def same(x): return x                      # keep the batch as built; torch would turn its tuples into lists
def loader(pairs, start, stop, workers):
    if workers == 0: return (pairs[i] for i in range(start, stop))
    from torch.utils.data import DataLoader
    return iter(DataLoader(pairs, batch_size=None, sampler=range(start, stop), num_workers=workers, prefetch_factor=4, multiprocessing_context="fork", collate_fn=same, timeout=300))

# ---------------------------------------------------------------------- features, all on the GPU
class Ear:
    """Phone curve, finish(), and the four streams of one clip. No verdict, z-score or threshold."""
    PAD, NF = 1024, 163840
    def __init__(s, dev, store=None):
        from scipy import signal
        s.dev, s.store, sr = dev, store, core.SR; t = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d, device=dev)
        f = np.fft.rfftfreq(s.NF, 1 / sr); _, H = signal.sosfreqz(core._LP, worN=2 * np.pi * f / sr); s.lp = t(np.abs(H) ** 2)          # sosfiltfilt is |H|^2 at zero phase
        p = np.clip(np.interp(np.log(np.maximum(f, 1)), np.log(np.geomspace(50, 7000, KNOTS)), np.arange(KNOTS)), 0, KNOTS - 1)
        W = np.zeros((KNOTS, len(f))); a = np.minimum(p.astype(int), KNOTS - 2); q = p - a; q = q * q * (3 - 2 * q)                       # smooth between knots, never above them
        W[a, np.arange(len(f))] += 1 - q; W[a + 1, np.arange(len(f))] += q; s.curve = t(W)
        s.win = torch.hann_window(8192, device=dev); fb = np.fft.rfftfreq(8192, 1 / sr); df = fb[1]; s.fine_f = fine_axis(); M = np.zeros((576, len(fb)))
        for i, c in enumerate(s.fine_f):
            lo, hi = c * 2 ** (-1 / 144), c * 2 ** (1 / 144)
            if hi - lo < df: lo, hi = c - df / 2, c + df / 2
            M[i] = np.clip(np.minimum(hi, fb + df / 2) - np.maximum(lo, fb - df / 2), 0, None); M[i] /= M[i].sum()
        s.fine = t(M); g = np.fft.rfftfreq(144000, 1 / sr); hp = np.clip((g - 900) / 200, 0, 1) * np.clip((7100 - g) / 200, 0, 1)
        s.band = t(np.concatenate([2 * hp, np.zeros(144000 - len(g))]))                                                                # one-sided: the analytic signal of 1 to 7 kHz
        hw = np.hanning(1800); hw /= hw.sum(); s.dft = torch.as_tensor(np.exp(-2j * np.pi * np.outer(np.arange(1800) / 200, rate_axis())) * hw[:, None] * 2, dtype=torch.complex64, device=dev)
        s.mel = t(np.load(os.path.join(LIB, "mel_basis.npy"))); s.mwin = torch.hann_window(800, periodic=False, device=dev)
        import contextlib
        from models.mn.model import get_model
        with contextlib.redirect_stdout(io.StringIO()): net = get_model(width_mult=1.0, pretrained_name=None)
        net.load_state_dict(torch.load(mn10_file(), map_location="cpu", weights_only=True)); s.net = net.eval().requires_grad_(False).to(dev)
    def logmel(s, x):
        """EfficientAT's AugmentMelSTFT in eval mode, same numbers. Written out so a torch or torchaudio change cannot break it."""
        x = x[:, 1:] - .97 * x[:, :-1]
        p = torch.stft(x, 1024, 320, 800, window=s.mwin, center=True, return_complex=True).abs() ** 2
        return ((torch.matmul(s.mel, p) + 1e-5).log() + 4.5) / 5
    def fetch(s, refs):
        if s.store is not None and refs[0] in s.store[0]:
            return s.store[1][torch.tensor([s.store[0][r] for r in refs], device=s.dev)].float() / 32768
        return torch.from_numpy(np.stack([clip_at(r) for r in refs]).astype(np.float32)).to(s.dev)
    @no_grad
    def render(s, x, knots):
        """x [n, 160000] -> phone curve and finish() -> 9 s at 16 kHz, and the same at 32 kHz for mn10."""
        x = x.to(s.dev).float(); P = s.PAD; kn = knots.to(s.dev).float()
        x = torch.cat([2 * x[:, :1] - x[:, 1:P + 1].flip(1), x, 2 * x[:, -1:] - x[:, -P - 1:-1].flip(1)], 1)
        X = torch.fft.rfft(x, s.NF) * (10 ** ((kn[:, :KNOTS] @ s.curve + kn[:, KNOTS:]) / 20) * s.lp)
        return torch.fft.irfft(X, s.NF)[:, P:P + 144000], 2 * torch.fft.irfft(X, 2 * s.NF)[:, 2 * P:2 * P + 288000]
    @no_grad
    def clip_feats(s, x, knots, chunk=64, keep=None):
        """Per clip: ear [4, 960], fine [2, 576], rhythm [200], loud [3]."""
        out = []
        for a in range(0, len(x), chunk):
            y, y32 = s.render(x[a:a + chunk], knots[a:a + chunk])
            if keep is not None: keep.append(y.cpu().numpy())
            with torch.autocast("cuda", torch.float16, enabled=s.dev.type == "cuda"): fm = s.net.features(s.logmel(y32)[:, None])          # the last map of _forward_impl(x, return_fmaps=True)
            if fm.shape[1:3] != (960, 4): raise RuntimeError(f"mn10 map is {tuple(fm.shape)}, expected [n, 960, 4, T]")
            S = torch.stft(y, 8192, 2048, window=s.win, center=False, return_complex=True).abs() * (2 / s.win.sum()); D = 10 * torch.log10(torch.matmul(s.fine, S ** 2) + 1e-11)
            env = torch.fft.ifft(torch.fft.fft(y) * s.band).abs().reshape(len(y), 1800, 80).mean(2); m = env.mean(1, keepdim=True)
            R = ((env - m) / (m + 1e-9)).to(torch.complex64) @ s.dft; rms = y.std(1) + 1e-9; seg = 20 * torch.log10(y.reshape(len(y), 9, -1).std(2) + 1e-9)
            out.append(dict(ear=fm.float().mean(3).transpose(1, 2), fine=torch.stack([D.mean(2), D.std(2)], 1), rhythm=20 * torch.log10(R.abs() + 1e-3),
                            loud=torch.stack([20 * torch.log10(rms), seg.std(1), 20 * torch.log10(y.abs().amax(1) / rms + 1e-9)], 1)))
        return {k: torch.cat([o[k] for o in out]) for k in out[0]}
    @no_grad
    def batch(s, b):
        """One batch of pairs -> the four views."""
        n = len(b["base"]); f = s.clip_feats(torch.cat([s.fetch(b["base"]), b["cur"].to(s.dev)]), torch.cat([b["kb"], b["kc"]]))
        g = torch.repeat_interleave(torch.arange(len(b["k"])), torch.tensor(b["k"])).to(s.dev)
        return views(*group_stats({k: v[:n] for k, v in f.items()}, g, len(b["k"])), {k: v[n:] for k, v in f.items()})

def fine_axis(): return 7000 * 2.0 ** ((np.arange(576) - 575) / 72)       # 27.6 to 7,000 Hz, 72 per octave
def rate_axis(): return 1 + .25 * np.arange(200)                          # 1 to 50.75 per second

def group_stats(f, g, n):
    """Mean and spread across the healthy clips of each pair."""
    c = torch.bincount(g, minlength=n).float(); mu, sd = {}, {}
    for k, v in f.items():
        z = torch.zeros((n, *v.shape[1:]), device=v.device); e = c.view(-1, *[1] * (v.dim() - 1)); mu[k] = z.index_add(0, g, v) / e
        sd[k] = (z.index_add(0, g, (v - mu[k][g]) ** 2) / (e - 1).clamp(min=1)).sqrt()
    return mu, sd

def views(mu, sd, cur):
    """Baseline mean, baseline spread, current, current minus mean. Levels (x + 60) / 20; spreads and differences / 5."""
    n = len(cur["loud"]); lev = lambda x: (x + 60) / 20
    two = lambda x: torch.stack([lev(x[:, 0]), *[x[:, i] / 5 for i in range(1, x.shape[1])]], 1)
    four = lambda k, f: [f(mu[k]), sd[k] / 5, f(cur[k]), (cur[k] - mu[k]) / 5]
    return dict(ear=torch.cat([mu["ear"], sd["ear"], cur["ear"], cur["ear"] - mu["ear"]], 1),
                fine=torch.cat(four("fine", two), 1).reshape(n, 8, 36, 16).permute(0, 2, 1, 3).reshape(n, 36, 128),
                rhythm=torch.stack(four("rhythm", lev), 1).reshape(n, 4, 8, 25).permute(0, 2, 1, 3).reshape(n, 8, 100), loud=torch.cat(four("loud", two), 1)[:, None])

def mn10_file():
    p = os.environ.get("DEZE_MN10") or os.path.join(TMP, "mn10_as.pt")
    for a in range(6):
        if os.path.exists(p) and sha(p) == MN10_SHA: return p
        try:
            import urllib.request
            t = f"{p}.{os.getpid()}"; urllib.request.urlretrieve(MN10_URL, t); os.replace(t, p)
        except Exception as e: log("mn10 download", type(e).__name__); time.sleep(5 * (a + 1))
    raise SystemExit("mn10 weights missing or changed")

def lm_dir():
    from huggingface_hub import snapshot_download
    for a in range(6):
        try: return snapshot_download(LM_ID, revision=LM_REV, allow_patterns=["*.json", "*.txt", "model.safetensors"], ignore_patterns=["onnx/*", "runs/*"])
        except Exception as e: log("language model download", type(e).__name__, str(e)[:200]); time.sleep(5 * (a + 1))
    raise SystemExit("cannot fetch the language model")

# ---------------------------------------------------------------------- models
class Streams(nn.Module):
    """Each stream: Linear, LayerNorm, GELU, Linear to d, plus learned position and stream vectors. [B, 61, d]"""
    DIM = dict(ear=(16, 960), fine=(36, 128), rhythm=(8, 100), loud=(1, 12))
    def __init__(s, d=576, rms=.1):
        super().__init__(); s.maps = nn.ModuleDict({k: nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d)) for k, (_, n) in s.DIM.items()})
        s.pos = nn.Parameter(torch.randn(NTOK, d) * rms * .3); s.kind = nn.Parameter(torch.randn(4, d) * rms * .3)
        for m in s.maps.values(): nn.init.normal_(m[3].weight, 0, rms / (d * .42) ** .5); nn.init.zeros_(m[3].bias)
        s.register_buffer("which", torch.repeat_interleave(torch.arange(4), torch.tensor([n for n, _ in s.DIM.values()])), persistent=False)
    def forward(s, v): return torch.cat([s.maps[k](v[k]) for k in s.DIM], 1) + s.pos + s.kind[s.which]

class Speaker(nn.Module):
    """Hearing and blind model. Blind: all 61 audio vectors are zero, in training and in test."""
    def __init__(s, lm, text, blind=False):
        super().__init__(); s.lm, s.text, s.blind, s.d = lm, text, blind, lm.config.hidden_size
        s.streams = Streams(s.d, float(lm.get_input_embeddings().weight.detach().std()))
        if blind:
            # A zero vector stays zero in every layer, so its true gradient on the weights is zero. But each norm multiplies that
            # gradient by 1/sqrt(eps) = 316, and 61 norms in a row overflow. So it is stopped at the zero positions. Nothing else changes.
            for n, q in lm.model.named_modules():
                if type(q).__name__.endswith("RMSNorm"): q.register_forward_hook(lambda m, i, o: torch.cat([o[:, :NTOK].detach(), o[:, NTOK:]], 1) if o.shape[1] > NTOK else o)
    def emb(s, ids): return s.lm.get_input_embeddings()(ids)
    @property
    def dev(s): return s.streams.pos.device
    def prefix(s, v, n):
        a = torch.zeros(n, NTOK, s.d, device=s.dev) if s.blind else s.streams(v)
        return torch.cat([a, s.emb(torch.tensor(s.text.prompt, device=s.dev)).expand(n, -1, -1).to(a.dtype)], 1)
    def logits(s, v, ids):
        """Logits that predict ids [B, L]. Padding sits on the right and is masked by the caller."""
        p = s.prefix(v, len(ids)); x = torch.cat([p, s.emb(ids.clamp(min=0))[:, :-1].to(p.dtype)], 1)
        return s.lm.lm_head(s.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, p.shape[1] - 1:])
    def loss(s, v, b):
        ids, w = b["ids"].to(s.dev), b["w"].to(s.dev)
        ce = F.cross_entropy(s.logits(v, ids).float().transpose(1, 2), ids.clamp(min=0), reduction="none"); c = w == 1
        return (ce * w).sum() / w.sum(), dict(claim=float((ce * c).sum().detach() / c.sum()))
    @no_grad
    def generate(s, v, n, max_new=40, claims_only=True, sample=False):
        """Token ids [n, L], greedy or sampled at temperature 1. Stops at the newline (claims) or at end-of-text."""
        x, past, done, out, stop = s.prefix(v, n), None, torch.zeros(n, dtype=torch.bool, device=s.dev), [], s.text.nl if claims_only else s.text.eot
        for _ in range(max_new):
            o = s.lm(inputs_embeds=x, past_key_values=past, use_cache=True); past = o.past_key_values; l = o.logits[:, -1].float()
            t = torch.multinomial(l.softmax(-1), 1)[:, 0] if sample else l.argmax(-1); t = torch.where(done, torch.full_like(t, s.text.eot), t)
            out.append(t); done = done | (t == stop) | (t == s.text.eot)
            if done.all(): break
            x = s.emb(t)[:, None]
        return torch.stack(out, 1)
    def claims(s, t):
        """Claims from tokens up to the newline. None if malformed or if the line never ends."""
        t = t.tolist(); return core.parse(s.text.tok.decode(t[:t.index(s.text.nl)])) if s.text.nl in t else None
    @no_grad
    def openings(s, v, n, values=True, max_new=12):
        """log P of the 12 openings as whole token strings, and for each kind the claim it would make if it had to open that way."""
        b = s.lm(inputs_embeds=s.prefix(v, n), use_cache=True); lp0 = b.logits[:, -1].float().log_softmax(-1); LP = torch.zeros(n, 12); forced = [[None] * 11 for _ in range(n)]; nl, semi = s.text.nl, s.text.semi
        for k, ids in enumerate(s.text.open):
            t = torch.tensor(ids, device=s.dev); o = s.lm(inputs_embeds=s.emb(t).expand(n, -1, -1), past_key_values=copy.deepcopy(b.past_key_values), use_cache=True); l = o.logits.float(); lp = lp0[:, ids[0]].clone()
            if len(ids) > 1: lp += l[:, :-1].log_softmax(-1).gather(2, t[1:].expand(n, -1)[..., None])[..., 0].sum(1)
            LP[:, k] = lp.cpu()
            if not values or k == 0: continue
            toks, done, l = [], torch.zeros(n, dtype=torch.bool, device=s.dev), l[:, -1]
            for _ in range(max_new):
                c = l.argmax(-1); c = torch.where(done, torch.full_like(c, nl), c); toks.append(c); done = done | (c == nl) | (c == semi)
                if done.all(): break
                o = s.lm(inputs_embeds=s.emb(c)[:, None], past_key_values=o.past_key_values, use_cache=True); l = o.logits[:, -1].float()
            for i, r in enumerate(torch.stack(toks, 1).tolist()):
                cut = next((j for j, c in enumerate(r) if c in (nl, semi)), None); q = core.parse(CLASSES[k] + s.text.tok.decode(r[:cut])) if cut is not None else None
                forced[i][k - 1] = q[0] if q else None
        return LP.numpy(), forced
    def save(s, d, extra=None):
        t = d + ".part"; shutil.rmtree(t, ignore_errors=True); os.makedirs(t); s.lm.save_pretrained(t); s.text.tok.save_pretrained(t)
        torch.save(dict(streams=s.streams.state_dict(), blind=s.blind, extra=extra or {}), os.path.join(t, "audio_maps.pt")); shutil.rmtree(d, ignore_errors=True); os.replace(t, d)

class NoLanguage(nn.Module):
    """Own copy of the same streams, then a plain network. No language model anywhere."""
    RANGE = dict(low=(200, 800), mid=(800, 2500), high=(2500, 5600), slow=(4, 10), fast=(10, 25)); REG = ("band", "level", "speed")
    def __init__(s):
        super().__init__(); s.streams = Streams(576, .1); s.small = nn.Linear(576, 64)
        s.body = nn.Sequential(nn.LayerNorm(3904), nn.Linear(3904, 1024), nn.GELU(), nn.Linear(1024, 512), nn.GELU())
        s.heads = nn.ModuleDict(dict(cls=nn.Linear(512, 12), yes=nn.Linear(512, 11), pitch=nn.Linear(512, 576), rate=nn.Linear(512, 200), band=nn.Linear(512, 15), reg=nn.Linear(512, 3)))
    def forward(s, v):
        h = s.body(s.small(s.streams(v)).flatten(1)); return {k: m(h).float() for k, m in s.heads.items()}
    def loss(s, v, b):
        o = s(v); n = len(b["truth"]); T = {k: np.full(n, -1) for k in ("pitch", "rate", "band")}; cls = np.zeros(n, int); yes = np.zeros((n, 11)); reg = np.full((n, 3), np.nan)
        for i, ch in enumerate(b["truth"]):
            for j, c in enumerate(sorted(ch, key=lambda c: KINDS.index(c["k"]))):
                k = CLASSES.index(f"{c['k']} {c['d']}"); yes[i, k - 1] = 1
                if j == 0: cls[i] = k
                if c["k"] == "tone": T["pitch"][i] = np.abs(np.log(fine_axis() / c["v"])).argmin()
                if c["k"] == "knock": T["rate"][i] = np.abs(rate_axis() - c["v"]).argmin()
                if c["k"] == "band": T["band"][i] = core.CENTRES.index(c["v"])
                if c["k"] in s.REG: reg[i, s.REG.index(c["k"])] = c["g"] / 5
        t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d, device=s.small.weight.device); ok = ~np.isnan(reg)
        ce = F.cross_entropy(o["cls"], t(cls)); L = ce + F.binary_cross_entropy_with_logits(o["yes"], t(yes, torch.float32))
        for k, y in T.items():
            if (y >= 0).any(): L = L + F.cross_entropy(o[k], t(y), ignore_index=-1)
        if ok.any(): L = L + F.huber_loss(o["reg"][t(ok, torch.bool)], t(reg[ok], torch.float32))
        return L, dict(claim=float(ce.detach()))
    def claim(s, o, i, k):
        kind, _, d = CLASSES[k].partition(" ")
        if kind in ("tone", "knock"):
            ax, l = (fine_axis(), o["pitch"][i]) if kind == "tone" else (rate_axis(), o["rate"][i]); lo, hi = s.RANGE[d]
            return dict(k=kind, d=d, v=float(ax[np.where((ax >= lo * .98) & (ax <= hi * 1.02), l, -1e9).argmax()]), g=None)
        return dict(k=kind, d=d, v=float(core.CENTRES[int(o["band"][i].argmax())]) if kind == "band" else None, g=float(o["reg"][i][s.REG.index(kind)] * 5))
    @no_grad
    def answers(s, v):
        """(log P of 12 classes, claims from the yes/no heads, one claim per kind). At most one claim per kind of change."""
        o = {k: x.cpu().numpy().astype(np.float64) for k, x in s(v).items()}; LP = o["cls"] - np.logaddexp.reduce(o["cls"], 1, keepdims=True); raw, forced = [], []
        for i in range(len(LP)):
            best = {}
            for k in np.argsort(-o["yes"][i]):
                if o["yes"][i][k] > 0: best.setdefault(CLASSES[k + 1].split()[0], s.claim(o, i, k + 1))
            raw.append(list(best.values())); forced.append([s.claim(o, i, k + 1) for k in range(11)])
        return LP, raw, forced
    def save(s, d, extra=None):
        os.makedirs(d, exist_ok=True); p = os.path.join(d, "nolang.pt"); torch.save(dict(state=s.state_dict(), extra=extra or {}), p + ".part"); os.replace(p + ".part", p)

def get_text(path=None):
    from transformers import AutoTokenizer
    return Text(AutoTokenizer.from_pretrained(path or lm_dir()))

def build(kind, dev, path=None, text=None):
    """kind: hearing, blind or nolang. path: a saved folder, or None for a fresh start."""
    torch.manual_seed(SEED)
    if kind == "nolang":
        m = NoLanguage()
        if path: m.load_state_dict(torch.load(os.path.join(path, "nolang.pt"), map_location="cpu", weights_only=False)["state"])
        return m.to(dev)
    from transformers import AutoModelForCausalLM
    src = path or lm_dir(); lm = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="sdpa"); m = Speaker(lm, text or get_text(src), blind=kind == "blind")
    if path:
        z = torch.load(os.path.join(path, "audio_maps.pt"), map_location="cpu", weights_only=False); m.streams.load_state_dict(z["streams"]); assert z["blind"] == m.blind
    return m.to(dev)

def amp(dev): return torch.autocast("cuda", torch.float16, enabled=dev.type == "cuda")

@no_grad
def answers(m, v, n, values=True):
    """(log P of 12 openings, raw greedy claims or None if malformed, forced claim per kind). The blind model hears nothing, so one answer serves every clip."""
    if isinstance(m, NoLanguage): return m.answers(v)
    if m.blind and n > 1:
        LP, r, f = answers(m, None, 1, values); return np.repeat(LP, n, 0), r * n, f * n
    LP, raw, forced = [], [], []
    for a in range(0, n, 128):
        q = None if m.blind else {k: x[a:a + 128] for k, x in v.items()}; c = min(128, n - a)
        with amp(m.dev): raw += [m.claims(t) for t in m.generate(q, c)]; l, f = m.openings(q, c, values)
        LP.append(l); forced += f
    return np.concatenate(LP).astype(np.float64), raw, forced

def tally(r, t): return core.score(r, t) if r is not None else (0, 1, len(t))      # a malformed answer counts as one false claim
def f1(tp, fp, fn): return 2 * tp / np.maximum(1e-9, 2 * tp + fp + fn)
def f1_of(raw, truth):
    tp, fp, fn = np.sum([tally(r, t) for r, t in zip(raw, truth)], 0); return dict(f1=float(f1(tp, fp, fn)), tp=int(tp), fp=int(fp), fn=int(fn))

# ---------------------------------------------------------------------- training
def schedule(step, c, total):
    """(factor for the maps, factor for the language model). Warm-up 300, cosine to 10%. The language model warms up when it joins."""
    cos = .1 + .9 * .5 * (1 + math.cos(math.pi * min(1, step / total))); w = lambda s: min(1, (s + 1) / c["warmup"])
    return w(step) * cos, (w(step - c["frozen"]) * cos if step >= c["frozen"] else 0.)

def dev_set(ear, D, text, n):
    """Fixed development pairs: unit 04, maker B, six healthy clips, current clips from the spare role. Features are cached, so each check is quick."""
    P = Pairs(D.units("dev"), D.rows, text, min(40, n), 5, kit="B", cur_role="spare", base_role="base", six=True); V, T = [], []
    for i in range(max(1, n // 40)): b = P[i]; V.append(ear.batch(b)); T += b["truth"]
    return {k: torch.cat([v[k] for v in V]) for k in V[0]}, T

@no_grad
def greedy(m, V, n):
    if isinstance(m, NoLanguage): return m.answers(V)[1]
    with amp(m.dev):
        if m.blind: return [m.claims(m.generate(None, 1)[0])] * n
        return [m.claims(t) for a in range(0, n, 100) for t in m.generate({k: x[a:a + 100] for k, x in V.items()}, min(100, n - a))]

def dev_check(m, V, T):
    was = m.training; m.eval(); raw = greedy(m, V, len(T)); m.train(was)
    return dict(**f1_of(raw, T), silent=float(np.mean([x == [] for x in raw])), malformed=float(np.mean([x is None for x in raw])))

def train_model(kind, dev, D, text, c, out, guard, ear=None, cache=None, fixed=None):
    """Train one model. Leaves out/<kind> (best on development F1) and out/<kind>_curve.json. fixed: one batch and its features, for the overfit test."""
    total = c["frozen"] + c["joint"]; cuda = dev.type == "cuda"
    if cuda: torch.cuda.reset_peak_memory_stats()
    m = build(kind, dev, text=text); m.train(); t0 = time.time(); micro = c.get("micro", 1)
    lm_p = [] if kind == "nolang" else list(m.lm.parameters()); maps = [p for n, p in m.named_parameters() if not n.startswith("lm.")]
    opt = torch.optim.AdamW([dict(params=maps, lr=0.)] + ([dict(params=lm_p, lr=0.)] if lm_p else []), weight_decay=.01); sc = torch.amp.GradScaler("cuda", enabled=cuda)
    rec = dict(kind=kind, cfg=c, steps_planned=total, loss=[], dev=[], best=None, stopped="finished"); ck = time.time(); acc, tw, step, pace, tb = [], 0., 0, [], time.time(); quiet = 0
    P = Pairs(D.units("train"), D.rows, text, c["batch"], 1, audio=kind != "blind"); it = None if fixed else loader(P, 0, total, c["workers"])
    def check():
        r = dict(step=step, seconds=round(time.time() - t0), **dev_check(m, *cache)); rec["dev"].append(r); log(kind, "dev", r)
        if rec["best"] is None or r["f1"] > rec["best"]["f1"]: rec["best"] = r; m.save(os.path.join(out, kind), extra=r)
        jdump(rec, os.path.join(out, kind + "_curve.json"))
    while step < total:
        if guard.out(): rec["stopped"] = f"time guard at step {step}"; log(kind, rec["stopped"]); break
        a, b = schedule(step, c, total); joint = step >= c["frozen"]; opt.param_groups[0]["lr"] = a * (c["lr_map_joint"] if joint else c["lr_map"])
        for p in lm_p: p.requires_grad_(joint)
        if lm_p: opt.param_groups[1]["lr"] = b * c["lr_lm"]
        tq = time.time(); B = fixed[0] if fixed else next(it); tw += time.time() - tq
        while True:
            try:
                opt.zero_grad(set_to_none=True); V = None if kind == "blind" else fixed[1] if fixed else ear.batch(B); n = len(B["truth"]); ls = cl = 0.
                for q in range(micro):
                    sl = slice(q * n // micro, (q + 1) * n // micro); bb = dict(ids=B["ids"][sl], w=B["w"][sl], truth=B["truth"][sl]); vv = None if V is None else {k: x[sl] for k, x in V.items()}
                    with amp(dev): l, i = m.loss(vv, bb)
                    sc.scale(l / micro).backward(); ls += float(l.detach()) / micro; cl += i["claim"] / micro
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 2: raise
                micro = 2; torch.cuda.empty_cache(); log(kind, "out of memory: two accumulation steps from here")
        if not math.isfinite(ls):                                # one bad fp16 batch is skipped and counted; twenty stop the run
            rec["skipped"] = rec.get("skipped", 0) + 1; log(kind, "loss is", ls, "at step", step)
            if rec["skipped"] > 20: raise RuntimeError(f"{kind}: more than 20 batches without a finite loss")
            opt.zero_grad(set_to_none=True); step += 1; continue
        sc.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0))
        if math.isfinite(gn): quiet = 0
        else:
            quiet += 1; rec["bad_grads"] = rec.get("bad_grads", 0) + 1             # the scaler skips this update and halves its scale
            if quiet > 25: raise RuntimeError(f"{kind}: 25 updates in a row without a finite gradient, at step {step}")
            if not cuda: opt.zero_grad(set_to_none=True)
        sc.step(opt); sc.update(); acc.append((ls, cl)); step += 1
        if step % 25 == 0 or step == total:
            q = np.mean(acc, 0); acc = []; rec["loss"].append([step, float(q[0]), float(q[1])]); pace.append((time.time() - tb) / ((step - 1) % 25 + 1)); tb = time.time(); rec["sec_per_step"] = float(np.median(pace[-8:])); rec["wait_share"] = tw / (time.time() - t0)
            if step % 100 == 0 or total < 300: log(kind, "step", step, "loss %.3f claim %.3f" % tuple(q), "s/step %.3f" % rec["sec_per_step"], "wait %.2f" % rec["wait_share"])
            if fixed and q[1] < c["stop_claim"]: break
        if cache and (step % c["dev_every"] == 0 or step == total): check()
        if time.time() - ck > c["ckpt_s"]: m.save(os.path.join(TMP, kind + "_last"), extra=dict(step=step)); ck = time.time()
        if step % 25 == 0: tb = time.time()                     # checks and saves stay out of the pace
    if cache and rec["stopped"] != "finished": check()
    L = [x[2] for x in rec["loss"]]; q = max(1, len(L) // 10)
    rec.update(steps=step, micro=micro, seconds=round(time.time() - t0), peak_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else None, claim_loss_drop_last_tenth=float(np.mean(L[-2 * q:-q]) - np.mean(L[-q:])) if len(L) >= 4 else None)
    if cache: jdump(rec, os.path.join(out, kind + "_curve.json"))
    return m, rec

def gpu_store(D, dev):
    """Every training clip as int16 on the GPU, about 1.7 GB."""
    refs = [r for k, v in D.rows.items() if k[3] == "pair" for r in v]; X = torch.empty(len(refs), 160000, dtype=torch.int16, device=dev)
    for a in range(0, len(refs), 256): X[a:a + 256] = torch.from_numpy(np.stack([raw_at(r) for r in refs[a:a + 256]])).to(dev)
    return {r: i for i, r in enumerate(refs)}, X

def part(gpu, kinds, c, out, limit):
    """Runs in its own process, one per GPU."""
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(1)
        z = torch.randn(2000, 2000, device=dev); name = torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"; norm = float((z @ z).norm()); log("gpu", gpu, name, "matmul", norm)
        jdump(dict(gpu=gpu, name=name, matmul=norm), os.path.join(out, f"gpu{gpu}.json"))
        D = Data(); text = get_text(); ear = Ear(dev, gpu_store(D, dev)); cache = dev_set(ear, D, text, c["dev_pairs"]); guard = Guard(limit)
        for k in kinds:
            cc = dict(c, frozen=0, joint=max(1, (c["frozen"] + c["joint"]) // 2)) if k == "blind" else c        # zeroed audio leaves the maps nothing to learn, see DEVIATIONS.md
            if "steps" in c: cc = dict(cc, frozen=c["steps"][k][0], joint=c["steps"][k][1])                          # smoke only
            train_model(k, dev, D, text, cc, out, guard, ear, cache); torch.cuda.empty_cache()
    except BaseException as e:
        jdump(dict(error=repr(e), trace=traceback.format_exc()), os.path.join(out, f"error_gpu{gpu}.json")); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)

def join_all(ps, limit):
    """Wait for the child processes, at most ten minutes past their own time limit. A stuck one is stopped, so the kernel still ends by itself."""
    for p in ps: p.join(max(1, min(36000, limit + 600 - (time.time() - T0))))
    for p in ps:
        if p.is_alive():
            log("STUCK process stopped", p.name); p.terminate(); p.join(20)
            if p.is_alive(): p.kill(); p.join(20)
    return [p.exitcode for p in ps]

def run_parts(c, out, limit):
    """GPU 0: hearing. GPU 1: blind for half the steps, then no-language in full."""
    import multiprocessing as mp
    os.makedirs(out, exist_ok=True); lm_dir(); mn10_file(); ctx = mp.get_context("fork")
    ps = [ctx.Process(target=part, args=(0, ["hearing"], c, out, limit)), ctx.Process(target=part, args=(1, ["blind", "nolang"], c, out, limit))]
    for p in ps: p.start()
    return join_all(ps, limit)
# ====================================================================== the test battery, the speaking rule and the rivals
V_KINDS = ("new_tone", "periodic_impulse", "band_delta", "level_delta", "speed_shift", "lost_tone", "impulsiveness", "centroid_shift", "flatness_shift")
V_SAYABLE = 5                                                            # the first five can be written in the claim grammar
SIZES = dict(base=60, price=63, threshold=99, healthy=150, sham=75, single=40, multi=100, am=40, fault=100, sham_b=75, bits=40)
F1_SETS, NAMED = ("healthy", "sham", "single", "multi"), ("tone", "knock", "band", "level")

def margins(b, c):
    """Every verifier claim with its strength: how far past its own gate it sits. From pilot_priced.py."""
    cl, t, g = dv.claims_from(b, c); out = []
    if g and not cl: return out
    for k in cl:
        n = k["kind"]
        if n == "speed_shift": s = abs(k["ratio"] - 1) / dv.SPEED_RATIO
        elif n == "level_delta": s = min(abs(t["level"]["z"]) / dv._line(b, "level"), abs(k["delta_db"]) / dv.LEVEL_DB)
        elif n == "band_delta":
            j = int(np.argmin([abs(r["band_hz"][0] - k["band_hz"][0]) for r in t["bands"]])); r = t["bands"][j]; s = min(abs(r["rel_z"]) / dv._line(b, f"band{j}"), abs(r["rel_db"]) / dv.BAND_DB)
        elif n in ("new_tone", "lost_tone"): s = k["prominence_db"] / dv.TONE_PROM_DB
        elif n == "periodic_impulse": s = min(k["strength"] / dv.PERIOD_MIN, (t["period"]["cur"] - t["period"]["base"]) / dv.PERIOD_GAIN)
        elif n == "impulsiveness": s = min(t["kurtosis"]["z"] / dv._line(b, "kurtosis"), k["kurtosis"] / dv.KURT_MIN)
        else: q = "centroid" if n == "centroid_shift" else "flatness"; s = abs(t[q]["z"]) / dv._line(b, q)
        out.append((n, float(s), k))
    return out

def sayable(c):
    """A verifier claim in our grammar, or None. From test_core.py."""
    k = c["kind"]; ud = lambda v: "up" if v > 0 else "down"
    if k == "new_tone": return dict(k="tone", d="", v=c["hz"], g=None)
    if k == "periodic_impulse": return dict(k="knock", d="", v=c["rate_hz"], g=None)
    if k == "band_delta": return dict(k="band", d=ud(c["delta_db"]), v=(c["band_hz"][0] * c["band_hz"][1]) ** .5, g=abs(c["delta_db"]))
    if k == "level_delta": return dict(k="level", d=ud(c["delta_db"]), v=None, g=abs(c["delta_db"]))
    if k == "speed_shift": return dict(k="speed", d=ud(c["ratio"] - 1), v=None, g=100 * abs(c["ratio"] - 1))

# ---------------------------------------------------------------------- CPU workers
class Inline:
    """Stand-in for the process pool, for machines without fork."""
    class R:
        def __init__(s, v): s.v = v
        def result(s): return s.v
    def submit(s, f, *a): return s.R(f(*a))
    def shutdown(s, *a, **k): pass
def workers(n):
    """Must be called before the GPU is touched: the workers are forked copies."""
    if not hasattr(os, "fork") or n == 0: return Inline()
    import multiprocessing as mp
    ex = cf.ProcessPoolExecutor(n, mp_context=mp.get_context("fork")); ex.submit(os.getpid).result(); return ex
def w_enrol(path, rows, out):
    import pickle
    A = np.load(path, mmap_mode="r"); b = dv.calibrate([dv.measure_one(np.asarray(A[r], np.float64)) for r in rows]); pickle.dump(b, open(out, "wb")); return True
_BASE = {}
def w_verify(path, rows, bpaths):
    import pickle
    A = np.load(path, mmap_mode="r"); out = []
    for r, p in zip(rows, bpaths):
        if p not in _BASE: _BASE[p] = pickle.load(open(p, "rb"))
        out.append(margins(_BASE[p], dv.measure_one(np.asarray(A[r], np.float64))))
    return out

# ---------------------------------------------------------------------- what gets tested
def make_items(D, unit, snr, z):
    """Every clip of one unit's test. Maker B builds all changes. Price and threshold clips keep the phone still; in every other set, half the phones moved."""
    rng = np.random.default_rng([SEED, 77, TYPES.index(unit[0]), int(unit[1]), int(snr)]); R = lambda r: D.rows[(*unit, snr, r)]; out = []
    def add(st, role, i, op="raw", ch=(), us=(), moved=False, cls="none", slot=None):      # slot: place inside its set. Pairs of places share a baseline set, one with the phone still and one moved
        out.append(dict(set=st, role=role, src=i, ref=R(role)[i], op=op, truth=list(ch), u=list(us), moved=bool(moved), cls=cls, bset=(i if slot is None else slot) // 2 % 10, seed=[SEED, 78, TYPES.index(unit[0]), int(unit[1]), int(snr), len(out)]))
    for i in range(z["price"]): add("price", "price", i)
    for i in range(z["threshold"]): add("threshold", "threshold", i)
    for i in range(z["healthy"]): add("healthy", "test", i, moved=i % 2)
    src = iter([]); n = z["healthy"]
    def nxt():
        nonlocal src
        i = next(src, None)
        if i is None: src = iter(rng.permutation(n)); i = next(src)
        return int(i)
    for i in range(z["sham"]): add("sham", "test", nxt(), "sham", moved=i % 2, slot=i)
    for c in CLASSES[1:]:
        for i in range(z["single"]): u = float(rng.uniform()); add("single", "test", nxt(), "change", [core.draw(c, rng, u)], [u], i % 2, c, slot=i)
    for i in range(z["multi"]): ch, us = draw_changes(rng, int(rng.choice([2, 3], p=[.75, .25]))); add("multi", "test", nxt(), "change", ch, us, i % 2, "multi", slot=i)
    for i in range(z["am"]): add("am", "test", nxt(), "am", moved=i % 2, cls="am", slot=i)
    for i in range(min(z["fault"], len(R("fault")))): add("fault", "fault", i, moved=i % 2, cls="fault")
    for i in range(z["sham_b"]): add("sham_b", "test", nxt(), "sham_b", moved=i % 2, slot=i)           # last, so every clip above keeps its draw
    return out

def slots_lm(LP, raw, forced, items):
    """Eleven slots per clip, one per claim kind. s(k) = P(k) / (P(k) + P(none))."""
    n = len(items); S = 1 / (1 + np.exp(np.clip(LP[:, :1] - LP[:, 1:], -700, 700))); has = np.zeros((n, 11), bool); hit = has.copy(); fh = has.copy()
    for i, it in enumerate(items):
        for c in raw[i] or []: k = CLASSES.index(f"{c['k']} {c['d']}") - 1; has[i, k] = True; hit[i, k] |= any(core.hit(c, t) for t in it["truth"])
        for k, c in enumerate(forced[i]): fh[i, k] = c is not None and any(core.hit(c, t) for t in it["truth"])
    return dict(S=S, kd=np.tile(np.arange(11), (n, 1)), K=11, has=has, hit=hit, fhit=fh, tally=np.array([tally(r, it["truth"]) for r, it in zip(raw, items)]), LP=LP, raw=raw)

def slots_verifier(M, items, grammar):
    """One slot per claim. grammar=True keeps only the five kinds the claim grammar can say."""
    M = [[q for q in m if not grammar or V_KINDS.index(q[0]) < V_SAYABLE] for m in M]; n, w = len(M), max(1, max(len(m) for m in M)); S = np.zeros((n, w)); kd = np.full((n, w), -1); has = np.zeros((n, w), bool); hit = has.copy(); raw = []
    for i, m in enumerate(M):
        for j, (k, s, c) in enumerate(m):
            q = sayable(c); S[i, j], kd[i, j], has[i, j] = s, V_KINDS.index(k), True; hit[i, j] = q is not None and any(core.hit(q, t) for t in items[i]["truth"])
        raw.append([q for q in (sayable(c) for _, _, c in m) if q])
    return dict(S=S, kd=kd, K=len(V_KINDS), has=has, hit=hit, fhit=hit, tally=np.array([tally(r, it["truth"]) for r, it in zip(raw, items)]), LP=None, raw=raw)

def slots_score(a):
    """A contestant that only says how far the clip is from healthy."""
    a = np.maximum(np.asarray(a, float), 0)[:, None]; z = np.zeros(a.shape, bool); return dict(S=a, kd=np.zeros(a.shape, int), K=1, has=z, hit=z, fhit=z, tally=None, LP=None, raw=None)

def battery(D, unit, snr, z, models, ear, pool, other, tmp, verifier=True):
    """Run every contestant on one unit at one noise level. other: (unit, role) whose healthy clips stand in for the baseline swap."""
    t0 = time.time(); items = make_items(D, unit, snr, z); n = len(items); rng = np.random.default_rng([SEED, 79, TYPES.index(unit[0]), int(unit[1]), int(snr)]); ns = z["base"] // 6
    for it in items: it["bset"] %= ns
    ph = [phone(rng) for _ in range(ns)]; kb = torch.tensor(np.array([ph[i // 6] + jitter(rng) for i in range(6 * ns)]), dtype=torch.float32); g = torch.arange(6 * ns, device=ear.dev) // 6
    kc = torch.tensor(np.array([(phone(rng) if it["moved"] else ph[it["bset"]]) + jitter(rng) for it in items]), dtype=torch.float32); keep = []
    mu, sd = group_stats(ear.clip_feats(ear.fetch(D.rows[(*unit, snr, "base")][:6 * ns]), kb, keep=keep), g, ns); os.makedirs(tmp, exist_ok=True); tag = os.path.join(tmp, f"{unit[0]}_{unit[1]}_{snr}")
    bf, cfn = tag + "_base.npy", tag + "_cur.npy"; np.save(bf, np.concatenate(keep)); pk = [f"{tag}_{i}.pkl" for i in range(ns)]
    if verifier: en = [pool.submit(w_enrol, bf, list(range(6 * i, 6 * i + 6)), pk[i]) for i in range(ns)]
    A = np.lib.format.open_memmap(cfn, mode="w+", dtype=np.float32, shape=(n, 144000)); F_, C = [], 64
    for a in range(0, n, C):
        b = items[a:a + C]; x = [pool.submit(edit, it["ref"], it["op"], it["truth"], it["seed"], "B") for it in b]; keep = []
        F_.append(ear.clip_feats(torch.from_numpy(np.stack([r.result() for r in x])), kc[a:a + C], keep=keep)); A[a:a + C] = np.concatenate(keep)
    A.flush(); del A; cur = {k: torch.cat([f[k] for f in F_]) for k in F_[0]}; bi = torch.tensor([it["bset"] for it in items], device=ear.dev); pick = lambda q, i: {k: v[i] for k, v in q.items()}
    if verifier:
        for r in en: r.result()
        fut = [pool.submit(w_verify, cfn, list(range(a, min(n, a + 16))), [pk[items[i]["bset"]] for i in range(a, min(n, a + 16))]) for a in range(0, n, 16)]
    V = views(pick(mu, bi), pick(sd, bi), cur); con, f1i = {}, np.array([i for i, it in enumerate(items) if it["set"] in F1_SETS])
    ou, role = other; mo, so = group_stats(ear.clip_feats(ear.fetch(D.rows[(*ou, snr, role)][:6 * ns]), kb), g, ns); fi = torch.tensor(f1i, device=ear.dev); VS = views(pick(mo, bi[fi]), pick(so, bi[fi]), pick(cur, fi))
    for name, m in models.items():
        m.eval(); con[name] = slots_lm(*answers(m, V, n), items); q = greedy(m, VS, len(f1i)); con[name]["base_swap"] = np.array([tally(r, items[i]["truth"]) for r, i in zip(q, f1i)])
    zz = (cur["fine"][:, 0] - mu["fine"][bi, 0]) / sd["fine"][bi, 0].clamp(min=.5)
    con["spectral rule"] = slots_score(zz.reshape(n, 36, 16).mean(2).abs().amax(1).cpu().numpy()); con["mn10 distance"] = slots_score((cur["ear"] - mu["ear"][bi]).flatten(1).norm(dim=1).cpu().numpy())
    if verifier:
        M = [m for r in fut for m in r.result()]; con["verifier"] = slots_verifier(M, items, False); con["verifier, sayable kinds"] = slots_verifier(M, items, True)
    for p in (bf, cfn, *pk):
        if os.path.exists(p):
            try: os.remove(p)
            except OSError: pass
    sw = np.full(len(f1i), -1); rs = np.random.default_rng([SEED, 80]); say = [core.say(items[i]["truth"]) for i in f1i]        # current swap: audio from another pair of this unit whose truth differs
    for a in range(len(f1i)):
        while sw[a] < 0:
            j = int(rs.integers(len(f1i)))
            if say[j] != say[a]: sw[a] = j
    for name in models: raw = con[name]["raw"]; con[name]["cur_swap"] = np.array([tally(raw[f1i[sw[a]]], items[f1i[a]]["truth"]) for a in range(len(f1i))])
    log("battery", unit, snr, "clips", n, "seconds", round(time.time() - t0)); return dict(unit=unit, snr=snr, items=items, f1i=f1i, con=con, z=z)

# ---------------------------------------------------------------------- the speaking rule and the numbers
def price_compare(c, pi):
    """R[i, j, p]: does price clip p reach the strength of slot j, in the same kind?"""
    top = np.zeros((len(pi), c["K"]))
    for a, i in enumerate(pi):
        for j in range(c["S"].shape[1]):
            if c["kd"][i, j] >= 0: top[a, c["kd"][i, j]] = max(top[a, c["kd"][i, j]], c["S"][i, j])
    return (top[:, np.maximum(c["kd"], 0)].transpose(1, 2, 0) >= c["S"][..., None])

def bar_values(c, R, wp):
    """Flat: the strength. Priced: -log2 p(k), ties broken by strength. Returns a[i, j]; empty slots get 0."""
    if R is None: a = c["S"]
    else: s = c["S"]; a = -np.log2((1 + R @ wp) / (1 + len(wp))) + .01 * s / (1 + s)
    return np.where((c["kd"] >= 0) & (c["S"] > 0), a, 0.)

def clears(a, At, wt):
    """May speak if fewer than 10 of the 99 threshold clips reach this value. With n clips: fewer than (n + 1) / 10."""
    o = np.argsort(At); w = np.concatenate([[0.], np.cumsum(wt[o])]); reach = w[-1] - w[np.searchsorted(At[o], a, side="left")]; return (reach < .1 * (wt.sum() + 1)) & (a > 0)

def auc(pos, neg, wp, wn):
    o = np.argsort(neg); w = np.concatenate([[0.], np.cumsum(wn[o])]); lo, hi = w[np.searchsorted(neg[o], pos, "left")], w[np.searchsorted(neg[o], pos, "right")]
    return float((wp * (lo + hi) / 2).sum() / max(1e-9, wp.sum() * w[-1]))

def fit_bits(rs, name):
    """Twelve bias terms and one temperature, fitted on development units only."""
    from scipy.optimize import minimize
    X, y = [], []
    for r in rs: i, t = bits_items(r); X.append(r["con"][name]["LP"][i]); y.append(t)
    X = np.concatenate(X); X = X - X.max(1, keepdims=True); y = np.concatenate(y)
    def f(p):
        l = X * np.exp(p[12]) + p[:12]; l = l - np.logaddexp.reduce(l, 1, keepdims=True); q = np.exp(l); e = q.copy(); e[np.arange(len(y)), y] -= 1
        return -l[np.arange(len(y)), y].mean() + 1e-4 * (p ** 2).sum(), np.append(e.mean(0), (e * X).sum(1).mean() * np.exp(p[12])) + 2e-4 * p
    return minimize(f, np.zeros(13), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x.tolist()
def bits_items(r):
    """Forty healthy clips and forty of each kind."""
    it = r["items"]; h = [i for i, a in enumerate(it) if a["set"] == "healthy"][:r["z"]["bits"]]; s = [i for i, a in enumerate(it) if a["set"] == "single"]
    return np.array(h + s), np.array([0] * len(h) + [CLASSES.index(it[i]["cls"]) for i in s])
def true_bits(LP, y, p):
    l = (LP - LP.max(1, keepdims=True)) * math.exp(p[12]) + np.array(p[:12]); return -(l - np.logaddexp.reduce(l, 1, keepdims=True))[np.arange(len(y)), y] / math.log(2)

def numbers(r, calib, draws):
    """All measures for one unit. Row 0 is the plain estimate; rows 1.. are bootstrap draws of whole source clips, shared by every contestant."""
    it, z = r["items"], r["z"]; S = np.array([a["set"] for a in it]); I = lambda s: np.flatnonzero(S == s); src = np.array([a["src"] for a in it]); role = np.array([a["role"] for a in it]); moved = np.array([a["moved"] for a in it]); kind = np.array([a["cls"].split()[0] for a in it]); cls = np.array([a["cls"] for a in it])
    rng = np.random.default_rng([SEED, 99, TYPES.index(r["unit"][0]), int(r["unit"][1])]); nt, nf = z["healthy"], max(1, len(I("fault"))); pi, ti = I("price"), I("threshold")
    mk = lambda n: np.concatenate([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), draws)]).astype(float); Ws, Wt, Wp, Wf = mk(nt), mk(len(ti)), mk(len(pi)), mk(nf)
    wm = lambda w, x: float((w * x).sum() / w.sum()) if w.sum() > 0 else float("nan"); named = np.isin(kind, NAMED) & (S == "single"); speed = (kind == "speed") & (S == "single"); bi, by = bits_items(r); out, extra = {}, {}
    for name, c in r["con"].items():
        Rp = price_compare(c, pi).astype(np.float32); q = {}; put = lambda k, v: q.setdefault(k, []).append(v); tb = true_bits(c["LP"][bi], by, calib[name]) if c["LP"] is not None and calib and name in calib else None
        for d in range(draws + 1):
            w = np.where(role == "fault", Wf[d][np.minimum(src, nf - 1)], Ws[d][np.minimum(src, nt - 1)])
            for bar in ("flat", "priced"):
                a = bar_values(c, None if bar == "flat" else Rp, Wp[d]); A = a.max(1); ok = clears(a, A[ti], Wt[d]); sp = ok.any(1); kept = c["has"] & ok; best = a.argmax(1)
                good = np.where(kept.any(1), (kept & c["hit"]).any(1), sp & c["fhit"][np.arange(len(a)), best])
                put(bar + " false alarms", wm(w[I("healthy")], sp[I("healthy")])); put(bar + " false alarms, phone still", wm(w[I("healthy")][~moved[I("healthy")]], sp[I("healthy")][~moved[I("healthy")]])); put(bar + " false alarms, phone moved", wm(w[I("healthy")][moved[I("healthy")]], sp[I("healthy")][moved[I("healthy")]]))
                put(bar + " recall", wm(w[named], good[named])); put(bar + " recall, no fallback", wm(w[named], (kept & c["hit"]).any(1)[named])); put(bar + " recall speed", wm(w[speed], good[speed])); put(bar + " spoke on a change", wm(w[S == "single"], sp[S == "single"]))
                for s in ("sham", "sham_b", "am"): put(f"{bar} spoke on {s}", wm(w[I(s)], sp[I(s)]))
                if len(I("fault")): put(bar + " fault AUC", auc(A[I("fault")], A[I("healthy")], w[I("fault")], w[I("healthy")])); put(bar + " spoke on faults", wm(w[I("fault")], sp[I("fault")]))
                if d == 0:
                    e = dict(recall_by_class={k: wm(w[(cls == k) & (S == "single")], good[(cls == k) & (S == "single")]) for k in CLASSES[1:]}, recall_phone_still=wm(w[named & ~moved], good[named & ~moved]), recall_phone_moved=wm(w[named & moved], good[named & moved]))
                    u = np.array([x["u"][0] if x["u"] else -1 for x in it]); e["recall_by_strength"] = [wm(w[named & (u >= b / 5) & (u < (b + 1) / 5)], good[named & (u >= b / 5) & (u < (b + 1) / 5)]) for b in range(5)]
                    e["am_says"] = dict(collections.Counter(CLASSES[best[i] + 1] if c["K"] == 11 else "spoke" for i in I("am") if sp[i])); lc = {}; rl = np.random.default_rng(5); H = A[I("healthy")]
                    for m in (9, 19, 39, 99):
                        if m <= len(ti): fa = [float(clears(H, A[rl.choice(ti, m, replace=False)], np.ones(m)).mean()) for _ in range(200 if m < len(ti) else 1)]; lc[m] = dict(mean=float(np.mean(fa)), sd=float(np.std(fa)), minutes=(m + 6 + (len(pi) if bar == "priced" else 0)) * 9 / 60, threshold_minutes=m * 9 / 60, provable=1 / (m + 1))
                    e["listening"] = lc; extra.setdefault(name, {})[bar] = e
            if c["tally"] is not None:
                wf = w[r["f1i"]]; put("f1 parts", (wf[:, None] * c["tally"][r["f1i"]]).sum(0))
                for k in ("cur_swap", "base_swap"):
                    if k in c: put(k + " parts", (wf[:, None] * c[k]).sum(0))
            if tb is not None: wb = w[bi]; put("bits", math.log2(12) - float(np.mean([np.average(tb[by == k], weights=wb[by == k]) for k in range(12) if wb[by == k].sum() > 0])))
        out[name] = {k: np.array(v) for k, v in q.items()}
        if c["raw"] is not None: h = I("healthy"); extra[name]["raw_false_claims_healthy"] = float(np.mean([c["raw"][i] != [] for i in h]))
    return dict(unit=r["unit"], snr=r["snr"], q=out, extra=extra)

def ci(v): v = np.asarray(v, float); d = v[1:][np.isfinite(v[1:])]; return dict(value=float(v[0]), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))) if len(d) else dict(value=float(v[0]))
def finish_f1(q): return {**{k: v for k, v in q.items() if not k.endswith("parts")}, **{k.replace(" parts", " f1").replace("f1 f1", "f1"): f1(*v.T) for k, v in q.items() if k.endswith("parts")}}
def pooled(N, name):
    """Claim counts are summed over units. Every other measure is the mean of the units."""
    qs = [n["q"][name] for n in N if name in n["q"]]; keys = set.intersection(*[set(q) for q in qs]); return finish_f1({k: sum(q[k] for q in qs) if k.endswith("parts") else np.mean([q[k] for q in qs], 0) for k in keys})

def gates(N, model_bar):
    """Section 10. model_bar, the hearing model's bar for G3, was chosen on development units."""
    P = {k: pooled(N, k) for k in N[0]["q"]}; H, G = P["hearing"], {}; g = lambda k, ok, **d: G.__setitem__(k, dict(passed=bool(ok), **d))
    if "blind" in P: g("G1 hears", H["f1"][0] - P["blind"]["f1"][0] >= .20 - 1e-9 and H["cur_swap f1"][0] <= .5 * H["f1"][0] + 1e-9, f1=ci(H["f1"]), blind=ci(P["blind"]["f1"]), gap=ci(H["f1"] - P["blind"]["f1"]), current_swap=ci(H["cur_swap f1"]))
    g("G2 compares", H["f1"][0] - H["base_swap f1"][0] >= .10 - 1e-9, f1=ci(H["f1"]), baseline_swap=ci(H["base_swap f1"]), drop=ci(H["f1"] - H["base_swap f1"]))
    riv = [(v, b) for v in P if v.startswith("verifier") for b in ("flat", "priced")]
    if riv:
        v, b = max(riv, key=lambda r: P[r[0]][r[1] + " recall"][0]); mine, his = model_bar + " recall", b + " recall"; per = {"_".join(n["unit"]): float(finish_f1(n["q"]["hearing"])[mine][0] - n["q"][v][his][0]) for n in N}; d = H[mine] - P[v][his]; fa = H[model_bar + " false alarms"]
        g("G3 beats hand-written rules", sum(x >= .10 - 1e-9 for x in per.values()) >= 3 and ci(d).get("lo", -1) > 0 and fa[0] <= .15 + 1e-9, model_bar=model_bar, rival=f"{v}, {b}", recall=ci(H[mine]), recall_no_fallback=ci(H[mine + ", no fallback"]), rival_recall=ci(P[v][his]), difference=ci(d), per_unit=per, false_alarms=ci(fa), rival_false_alarms=ci(P[v][b + " false alarms"]), all_rivals={f"{a}, {c}": float(P[a][c + " recall"][0]) for a, c in riv})
    if "bits" in H and "blind" in P: g("G4 bits", ci(H["bits"]).get("lo", -1) > 0 and not ci(P["blind"]["bits"]).get("lo", -1) > 0, hearing=ci(H["bits"]), blind=ci(P["blind"]["bits"]))
    if "nolang" in P: d = H["f1"] - P["nolang"]["f1"]; g("G5 language earns its place", d[0] > .02 + 1e-9 and ci(d).get("lo", -1) > 0, f1=ci(H["f1"]), nolang=ci(P["nolang"]["f1"]), difference=ci(d))
    d = H["priced recall"] - H["flat recall"]; g("G6 price helps", ci(d).get("lo", -1) > 0, priced=ci(H["priced recall"]), flat=ci(H["flat recall"]), difference=ci(d)); return G

def note_steps(G, tr):
    """G5 compares two trained models. Print their steps, and say so if they differ."""
    g, s = next((g for n, g in G.items() if n.startswith("G5")), None), {k: (tr or {}).get(k, {}).get("steps") for k in ("hearing", "nolang")}
    if g is not None: g.update(steps=s, unequal_training=s["hearing"] != s["nolang"])

def report(N, model_bar, label):
    names = list(N[0]["q"])
    return dict(label=label, units=["_".join(n["unit"]) for n in N], snr_db=N[0]["snr"], gates=gates(N, model_bar), pooled={k: {a: ci(b) for a, b in sorted(pooled(N, k).items())} for k in names},
                per_unit={"_".join(n["unit"]): {k: {a: ci(b) for a, b in sorted(finish_f1(n["q"][k]).items())} for k in names} for n in N}, detail={"_".join(n["unit"]): n["extra"] for n in N})

def save_answers(rs, path):
    """Every answer in plain text, so anyone can read what the models said."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rs:
            for i, it in enumerate(r["items"]):
                f.write(json.dumps(dict(unit="_".join(r["unit"]), snr=r["snr"], set=it["set"], src=it["src"], moved=it["moved"], truth=core.say(it["truth"]), strength=it["u"],
                        **{k: ("(malformed)" if c["raw"][i] is None else core.say([{**a, "v": a["v"] or 0, "g": a["g"] or 0} for a in c["raw"][i]])) for k, c in r["con"].items() if c["raw"] is not None})) + "\n")
# ====================================================================== runs
MINI = dict(base=12, price=9, threshold=19, healthy=12, sham=4, single=2, multi=4, am=4, fault=6, sham_b=4, bits=2)
MODELS = ("hearing", "blind", "nolang")
def versions():
    import scipy, transformers
    v = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__, numpy=np.__version__, scipy=scipy.__version__, lm=LM_ID, lm_revision=LM_REV, cpus=os.cpu_count(),
             core_sha256=sha(os.path.join(LIB, "deze_v0_core.py")), spec_sha256=sha(os.path.join(LIB, "BASELINE_SPEC.md")), verifier=dv.VERSION, verifier_sha256=sha(os.path.join(LIB, "deze_verify.py")), script_sha256=sha(os.path.abspath(__file__)))
    log("versions", json.dumps(v)); return v
def earlier(name):
    """A file left by an earlier run, found under /kaggle/input."""
    p = walk_for(name)
    if not p: raise SystemExit(f"{name} not found under {INPUT}")
    return p[0]
def weights_sha(root): return {k: {os.path.basename(p): sha(p) for p in sorted(glob.glob(os.path.join(root, k, "*"))) if p.endswith((".safetensors", ".pt"))} for k in MODELS if os.path.isdir(os.path.join(root, k))}
def load_models(root, dev): return {k: build(k, dev, os.path.join(root, k)).eval() for k in MODELS if os.path.isdir(os.path.join(root, k))}
def device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")
def all_numbers(rs, calibs, draws, pool):
    fs = [pool.submit(numbers, r, c, draws) for r, c in zip(rs, calibs)]; return [f.result() for f in fs]
def best_bar(N): P = pooled(N, "hearing"); return "priced" if P["priced recall"][0] > P["flat recall"][0] else "flat"
def lean(rs): return [{**r, "con": {k: dict(c) for k, c in r["con"].items()}} for r in rs]

def grammar_check():
    """3,300 claims written, read back and scored right."""
    rng = np.random.default_rng(3); n = 0
    for c in CLASSES[1:]:
        for _ in range(300): t = core.draw(c, rng); p = core.parse(core.say([t])); n += p is not None and core.score(p, [t]) == (1, 0, 0)
    assert core.parse("tone loud 3") is None and core.parse("") is None; return n

def dev_battery(D, root, dev, pool, z, units, draws, out, snr="6"):
    """The same battery as the sealed test, on development units. The swap baseline comes from training unit 00 of the same type."""
    ear = Ear(dev); ms = load_models(root, dev); rs = [battery(D, u, snr, z, ms, ear, pool, ((u[0], "00"), "price"), os.path.join(TMP, "battery")) for u in units]
    lm = [k for k in ms if rs[0]["con"][k]["LP"] is not None]; calib = {k: fit_bits(rs, k) for k in lm}
    loo = [{k: fit_bits([q for q in rs if q is not r], k) for k in lm} if len(rs) > 1 else calib for r in rs]        # development bits are scored with bias terms from the other units
    N = all_numbers(lean(rs), loo, draws, pool); return rs, N, calib, ms, ear

def run_smoke():
    res = dict(versions=versions(), checks={}, started=time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())); ck = res["checks"]
    def put(k, ok, **d): ck[k] = dict(ok=bool(ok), **d); log("CHECK", k, "PASS" if ok else "FAIL", json.dumps(d, default=str)[:600]); jdump(res, os.path.join(OUT, "smoke.json"))
    pool = workers(4); n = grammar_check(); put("2 grammar round trip", n == 3300, right=n)
    text = get_text(); o = text.check_openings(); put("3 openings", o["distinct"] and not o["clash"] and not o["not_prefix"], **o); sm = os.path.join(TMP, "smoke_parts")
    tl = float(os.environ.get("DEZE_SMOKE_LOOP_S", 420)); lim = time.time() - T0 + tl                        # real loops on both GPUs; the short limit makes the guard fire
    c = dict(CFG, frozen=50, joint=10 ** 6, warmup=30, dev_pairs=80, dev_every=200, steps={"hearing": (50, 10 ** 6), "blind": (0, 100), "nolang": (50, 10 ** 6)}); ex = run_parts(c, sm, lim); err = {p: open(p).read()[-1500:] for p in glob.glob(sm + "/error*.json")}
    g = [json.load(open(p)) for p in sorted(glob.glob(sm + "/gpu*.json"))]; put("1 both GPUs compute", len(g) == 2 and all(math.isfinite(x["matmul"]) and x["name"] != "cpu" for x in g), gpus=g, errors=err)
    cur = {k: json.load(open(f"{sm}/{k}_curve.json")) for k in MODELS if os.path.exists(f"{sm}/{k}_curve.json")}
    put("8 time guard", ex == [0, 0] and all("guard" in cur.get(k, {}).get("stopped", "") for k in ("hearing", "nolang")) and all(os.path.isdir(f"{sm}/{k}") for k in MODELS), exit_codes=ex, stopped={k: v["stopped"] for k, v in cur.items()}, files=sorted(os.listdir(sm)))
    sp = {k: v.get("sec_per_step") for k, v in cur.items()}; put("9 speed", len(sp) == 3 and all(sp.values()), sec_per_step=sp, steps={k: v["steps"] for k, v in cur.items()}, wait_share={k: v.get("wait_share") for k, v in cur.items()}, peak_gb={k: v.get("peak_gb") for k, v in cur.items()}, micro={k: v.get("micro") for k, v in cur.items()}, bad_grads={k: v.get("bad_grads", 0) for k, v in cur.items()}); res["sec_per_step"] = sp
    dev = device(); D = Data(); ear = Ear(dev); B = Pairs(D.units("train"), D.rows, text, 32, 2)[0]; V = ear.batch(B); sh = {k: list(v.shape) for k, v in V.items()}
    put("4 shapes", sh == dict(ear=[32, 16, 960], fine=[32, 36, 128], rhythm=[32, 8, 100], loud=[32, 1, 12]) and all(torch.isfinite(v).all() for v in V.values()), shapes=sh, rms={k: float(v.pow(2).mean().sqrt()) for k, v in V.items()})
    cf_ = dict(CFG, frozen=100, joint=900, warmup=30, stop_claim=.05, workers=0, lr_map_joint=1e-3); m, r = train_model("hearing", dev, D, text, cf_, sm, GUARD, fixed=(B, V)); m.eval(); roll = {k: v.roll(1, 0) for k, v in V.items()}
    def claim_loss(m, V):
        with no_grad, amp(dev): return m.loss(V, B)[1]["claim"]
    a, s = claim_loss(m, V), claim_loss(m, roll); nB = len(B["truth"]); fa, fs = f1_of(greedy(m, V, nB), B["truth"]), f1_of(greedy(m, roll, nB), B["truth"])
    put("5 overfits 32 pairs", a < .1 and s > 5 * a and fs["f1"] < .5 * fa["f1"], claim_loss=a, swapped_claim_loss=s, f1=fa["f1"], swapped_f1=fs["f1"], steps=r["steps"])
    bm, br = train_model("blind", dev, D, text, dict(cf_, frozen=0, joint=200), sm, GUARD, fixed=(B, V)); bl = claim_loss(bm.eval(), V); put("6 blind differs", bl > a + .1 and br["loss"][-1][2] < br["loss"][0][2], hearing=a, blind=bl, blind_curve=[x[2] for x in br["loss"]], blind_bad_grads=br.get("bad_grads", 0)); del bm
    p = os.path.join(TMP, "reload"); m.save(p); q = {k: v[:8] for k, v in V.items()}; say = lambda m: [text.tok.decode(t) for t in m.generate(q, min(8, nB), 80, claims_only=False).tolist()]
    with amp(dev): x = say(m); m2 = build("hearing", dev, p).eval(); y = say(m2)
    put("7 reload gives the same text", x == y, samples=x[:3], truth=[core.say(t) for t in B["truth"][:3]]); del m, m2; torch.cuda.empty_cache()
    try:
        rs, N, cal, _, _ = dev_battery(D, sm, dev, pool, MINI, D.units("dev")[:2], 20, OUT); rep = report(N, best_bar(N), "smoke only, numbers mean nothing"); card(rep, OUT); plots(rep, OUT); put("extra: battery runs", True, seconds=round(time.time() - T0), gates=sorted(rep["gates"]))
    except Exception as e: put("extra: battery runs", False, error=repr(e), trace=traceback.format_exc()[-1500:])
    try:                                                       # not one of the nine: two full-size RL steps on the smoke weights, to see that they fit
        rs = N = _ = None; del ear, V, roll, B; import gc; gc.collect(); torch.cuda.empty_cache()
        if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
        t = time.time(); r = rl_arm("A", sm, sm, GUARD, D, dict(RLC, steps=2, log=1), 40); put("extra: RL steps fit", len(r["curve"]) == 2, peak_gb=r["peak_gb"], seconds=round(time.time() - t), step_seconds=[x["seconds"] for x in r["curve"]], curve=r["curve"])
    except Exception as e: put("extra: RL steps fit", False, error=repr(e), trace=traceback.format_exc()[-1500:])
    res["passed"] = all(v["ok"] for k, v in ck.items() if k[0].isdigit()) and sum(k[0].isdigit() for k in ck) == 9; res["plan"] = plan(res); res["seconds"] = round(time.time() - T0); jdump(res, os.path.join(OUT, "smoke.json")); log("SMOKE", "PASS" if res["passed"] else "FAIL", res["plan"])

def run_cpucheck():
    """Not a run of the plan. A few tiny steps on a free CPU machine, to see that the code survives Kaggle's library versions, fork and file layout. Its numbers mean nothing."""
    res = dict(versions=versions(), note="code check on CPU, numbers mean nothing"); pool = workers(4); res["openings"] = {k: v for k, v in get_text().check_openings().items() if k != "openings"}; d = os.path.join(TMP, "parts")
    res["exit_codes"] = run_parts(dict(CFG, batch=2, dev_pairs=4, warmup=1, workers=1, steps={"hearing": (1, 2), "blind": (0, 2), "nolang": (1, 2)}), d, 1e9); res["errors"] = {os.path.basename(p): open(p).read() for p in glob.glob(d + "/error*.json")}; jdump(res, os.path.join(OUT, "cpucheck.json"))
    D = Data(); t = time.time(); rs, N, cal, ms, ear = dev_battery(D, d, device(), pool, MINI, D.units("dev")[:2], 20, OUT); rep = report(N, best_bar(N), "code check only, numbers mean nothing"); card(rep, OUT); plots(rep, OUT); samples(D, ms["hearing"], ear, OUT)
    res.update(battery_seconds=round(time.time() - t), gates=sorted(rep["gates"]), ok=res["exit_codes"] == [0, 0]); jdump(res, os.path.join(OUT, "cpucheck.json")); log("CPUCHECK", res["ok"])

def plan(smoke):
    """Section 12: if 6,000 steps need more than 2.8 h, cut joint steps. Floor 2,500; below that the language model stays frozen."""
    s = smoke["sec_per_step"]
    if not all(s.get(k) for k in MODELS): return None
    per = max(s["hearing"], s["blind"] / 2 + s["nolang"]); n = min(CFG["frozen"] + CFG["joint"], int(CFG["train_budget_h"] * 3600 / per) // 100 * 100)
    return dict(frozen=CFG["frozen"], joint=n - CFG["frozen"], total=n, hours=n * per / 3600) if n >= CFG["steps_floor"] else dict(frozen=n, joint=0, total=n, hours=n * per / 3600, note="language model frozen throughout")

def run_train():
    v = versions(); sm = json.load(open(earlier("smoke.json")))
    if not sm.get("passed"): raise SystemExit("smoke did not pass, so training does not start")
    D = Data(); pool = workers(4); p = sm["plan"]; c = dict(CFG, frozen=p["frozen"], joint=p["joint"]); log("plan", p); ex = run_parts(c, OUT, GUARD.end - .35 * 3600); log("exit codes", ex)
    if not os.path.isdir(os.path.join(OUT, "hearing")): raise SystemExit("no hearing model was saved")
    res = dict(label="development units, not a test", versions=v, plan=p, exit_codes=ex, missing_models=[k for k in MODELS if not os.path.isdir(os.path.join(OUT, k))], data_sha=D.sha, clips_dropped=D.dropped, weights_sha256=weights_sha(OUT), complete=False); jdump(res, os.path.join(OUT, "dev_results.json"))
    for k in MODELS:
        if os.path.exists(f"{OUT}/{k}_curve.json"): q = json.load(open(f"{OUT}/{k}_curve.json")); res.setdefault("training", {})[k] = {a: q.get(a) for a in ("best", "steps", "steps_planned", "stopped", "sec_per_step", "peak_gb", "skipped", "bad_grads", "claim_loss_drop_last_tenth")}
    dev_results(D, res, pool)

def dev_results(D, res, pool):
    """The development battery. A fault here is written down and the run still ends cleanly, so the weights stay usable; `devtest` then repeats this part alone."""
    f = os.path.join(OUT, "dev_results.json")
    try:
        dev = device(); rs, N, calib, ms, ear = dev_battery(D, OUT, dev, pool, SIZES, D.units("dev"), 2000, OUT); bar = best_bar(N); res.update(report(N, bar, res["label"]), calib=calib, model_bar=bar, note="The model's bar, the bias terms and the checkpoints were all picked on these units, so these numbers lean high."); note_steps(res["gates"], res.get("training")); res["G1_dev"] = res["gates"].get("G1 hears", {}).get("passed", False)
        res["complete"] = res["exit_codes"] == [0, 0] and not res["missing_models"]; jdump(res, f); log("DEV GATES", json.dumps({k: g["passed"] for k, g in res["gates"].items()}), "complete", res["complete"])
    except Exception as e: res.update(complete=False, battery_error=repr(e), battery_trace=traceback.format_exc()); jdump(res, f); log("BATTERY FAILED", res["battery_trace"]); return
    for what, go in (("answers", lambda: save_answers(rs, os.path.join(OUT, "dev_answers.jsonl.gz"))), ("samples", lambda: samples(D, ms["hearing"], ear, OUT)), ("card", lambda: card(res, OUT)), ("plots", lambda: plots(res, OUT))):
        try: go()
        except Exception as e: res.setdefault("extras_failed", {})[what] = traceback.format_exc(); jdump(res, f); log(what, "failed", repr(e))

def run_devtest():
    """Repair only: the weights of a finished train run are copied here and the development battery runs again. No training."""
    v = versions(); dr = earlier("dev_results.json"); root = os.path.dirname(dr); res = json.load(open(dr)); D = Data(); pool = workers(4)
    for k in MODELS:
        if os.path.isdir(os.path.join(root, k)): shutil.copytree(os.path.join(root, k), os.path.join(OUT, k))
        if os.path.exists(os.path.join(root, f"{k}_curve.json")): shutil.copy(os.path.join(root, f"{k}_curve.json"), OUT)
    if weights_sha(OUT) != res["weights_sha256"]: raise SystemExit("the copied weights differ from the ones train recorded")
    for k in ("battery_error", "battery_trace", "extras_failed"): res.pop(k, None)
    res.update(devtest_versions=v, complete=False); mn10_file(); dev_results(D, res, pool)

def samples(D, m, ear, out):
    """Forty answers in full, right or wrong, for a person to read."""
    P = Pairs(D.units("dev"), D.rows, m.text, 40, 6, kit="B", cur_role="spare", base_role="base", six=True)[0]; V = ear.batch(P)
    with amp(m.dev): t = m.generate(V, len(P["truth"]), 110, claims_only=False).tolist()
    with open(os.path.join(out, "samples_40.txt"), "w", encoding="utf-8") as f:
        f.write("Development units. Templated English. The changes were added by us. Not picked: these are the first forty.\n\n")
        for i, x in enumerate(t): f.write(f"{i + 1}. {'_'.join(P['unit'][i])} dB, phone moved: {P['moved'][i]}\n   added:  {core.say(P['truth'][i])}\n   answer: " + m.text.tok.decode([a for a in x if a != m.text.eot]).strip().replace("\n", " | ") + "\n")

# ---------------------------------------------------------------------- reinforcement learning, two arms
RLC = dict(prompts=16, samples=8, steps=600, new=40, kl=.05, lr_lm=5e-6, lr_map=5e-5, cap=6.0, log=25, slice=32)
def rl_price(root, out):
    """The frozen price table: one per training unit and noise level. h(k) = expected number of the 63 reserved healthy clips on which stage 1 claims kind k, from 8 samples each."""
    dev = device(); D = Data(); ear = Ear(dev); m = build("hearing", dev, os.path.join(root, "hearing")).eval(); T = {}; torch.manual_seed(SEED)
    for u in D.units("train"):
        for snr in SNRS:
            rng = np.random.default_rng([SEED, 90, TYPES.index(u[0]), int(u[1]), int(snr)]); B, C = D.rows[(*u, snr, "pair")], D.rows[(*u, snr, "price")][:63]; ns = min(60, len(B)) // 6; q = rng.permutation(len(B))[:6 * ns]; ph = [phone(rng) for _ in range(ns)]; g = torch.arange(6 * ns, device=dev) // 6; bi = torch.arange(len(C), device=dev) % ns
            t = lambda a: torch.tensor(np.array(a), dtype=torch.float32); mu, sd = group_stats(ear.clip_feats(ear.fetch([B[i] for i in q]), t([ph[i // 6] + jitter(rng) for i in range(6 * ns)])), g, ns)
            V = views({k: v[bi] for k, v in mu.items()}, {k: v[bi] for k, v in sd.items()}, ear.clip_feats(ear.fetch(C), t([ph[i % ns] + jitter(rng) for i in range(len(C))]))); h = np.zeros(11)
            for _ in range(8):
                for s in m.generate(V, len(C), RLC["new"], sample=True):
                    for k in {CLASSES.index(f"{c['k']} {c['d']}") - 1 for c in m.claims(s) or []}: h[k] += 1 / 8
            T["_".join((*u, snr))] = dict(h=h.tolist(), bits=np.minimum(-np.log2((1 + h) / (1 + len(C))), RLC["cap"]).tolist())
    P = Pairs(D.units("train"), D.rows, m.text, 40, 4); b = []
    for i in range(50):
        B = P[i]
        for r, tr, u in zip(greedy(m, ear.batch(B), len(B["truth"])), B["truth"], B["unit"]): b += [T["_".join(u)]["bits"][CLASSES.index(f"{c['k']} {c['d']}") - 1] for c, ok in judged(r, tr) if ok]
    jdump(dict(table=T, b=float(np.mean(b)) if b else 1.0, true_claims=len(b), classes=CLASSES[1:]), os.path.join(out, "price_table.json"))

def judged(claims, truth):
    """Each claim with whether it names a true change. A true change pays once. Same matching as score()."""
    left = list(truth); out = []
    for c in claims or []:
        j = next((i for i, t in enumerate(left) if core.hit(c, t)), None); out.append((c, j is not None))
        if j is not None: left.pop(j)
    return out
def reward(claims, truth, unit, price):
    if claims is None: return -1.0
    return sum((1.0 if price is None else price["table"]["_".join(unit)]["bits"][CLASSES.index(f"{c['k']} {c['d']}") - 1] / price["b"]) if ok else -1.0 for c, ok in judged(claims, truth))

def rl_backward(m, ref, V, tk, mask, adv, beta, size):
    """Policy and KL gradient of the whole batch, summed over slices of `size` answers. Same gradient as one pass; one fp32 pass of 128 answers would not fit a T4. Returns the KL."""
    tot, kl = mask.sum(), 0.
    for a in range(0, len(tk), size):
        e = slice(a, a + size); v = {k: x[e] for k, x in V.items()}; lp = m.logits(v, tk[e]).float().log_softmax(-1)
        with no_grad: lr_ = ref.logits(v, tk[e]).float().log_softmax(-1)
        k = ((lp.exp() * (lp - lr_)).sum(-1) * mask[e]).sum() / tot; (-(adv[e, None] * lp.gather(2, tk[e][..., None])[..., 0] * mask[e]).sum() / tot + beta * k).backward(); kl += float(k.detach()); del lp, lr_, k
    return kl

def rl_arm(arm, root, out, guard, D=None, c=RLC, dev_n=400):
    dev = device(); D = D or Data(); ear = Ear(dev); m = build("hearing", dev, os.path.join(root, "hearing")); ref = build("hearing", dev, os.path.join(root, "hearing")).eval().requires_grad_(False); cache = dev_set(ear, D, m.text, dev_n); price = json.load(open(os.path.join(out, "price_table.json"))) if arm == "B" else None
    torch.manual_seed(SEED + 1); m.eval(); maps = list(m.streams.parameters()); opt = torch.optim.AdamW([dict(params=maps, lr=c["lr_map"]), dict(params=list(m.lm.parameters()), lr=c["lr_lm"])], weight_decay=.01); P = Pairs(D.units("train"), D.rows, m.text, c["prompts"], 3); it = loader(P, 0, c["steps"], 1 if hasattr(os, "fork") else 0)
    rec = dict(arm=arm, cfg=c, start=dev_check(m, *cache), curve=[], stopped="finished"); S = c["samples"]; buf = []; t0 = time.time(); nl, eot = m.text.nl, m.text.eot
    for step in range(1, c["steps"] + 1):
        if guard.out(): rec["stopped"] = f"time guard at step {step}"; break
        B = next(it); V = {k: v.repeat_interleave(S, 0) for k, v in ear.batch(B).items()}; n = c["prompts"] * S; tk = m.generate(V, n, c["new"], sample=True); end = ((tk == nl) | (tk == eot)).int(); mask = ((end.cumsum(1) - end) == 0).float()
        cl = [m.claims(t) for t in tk]; R = torch.tensor([reward(x, B["truth"][i // S], B["unit"][i // S], price) for i, x in enumerate(cl)], device=dev).view(-1, S); sd = R.std(1, unbiased=False, keepdim=True); adv = torch.where(sd > 0, (R - R.mean(1, keepdim=True)) / sd.clamp(min=.1), torch.zeros_like(R)).view(-1)
        opt.zero_grad(set_to_none=True); kl = rl_backward(m, ref, V, tk, mask, adv, c["kl"], c["slice"]); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step()
        tl = [tally(x, B["truth"][i // S]) for i, x in enumerate(cl)]; buf.append((float(R.mean()), *np.sum(tl, 0), np.mean([x == [] for x in cl]), np.mean([len(x or []) for x in cl]), kl))
        if step % c["log"] == 0 or step == c["steps"]:
            q = np.array(buf); buf = []; r = dict(step=step, reward=q[:, 0].mean(), f1=float(f1(*q[:, 1:4].sum(0))), silent=q[:, 4].mean(), claims=q[:, 5].mean(), kl=q[:, 6].mean(), seconds=round(time.time() - t0))
            if step % 100 == 0: r["dev"] = dev_check(m, *cache)
            rec["curve"].append(r); log("arm", arm, json.dumps(r, default=float)); jdump(rec, os.path.join(out, f"arm{arm}_curve.json"))
            if r["silent"] > .9 or r["kl"] > .5: rec["stopped"] = f"stopped at step {step}: silent {r['silent']:.2f}, KL {r['kl']:.2f}"; break
    m.save(os.path.join(out, f"arm{arm}"), extra=dict(arm=arm)); rec["end"] = dev_check(m, *cache); rec["claims_dev"] = confident_claims(m, *cache); rec["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None; jdump(rec, os.path.join(out, f"arm{arm}_curve.json")); return rec

@no_grad
def confident_claims(m, V, T):
    """Every greedy development claim: (log probability of its tokens, true or false)."""
    out = []
    for a in range(0, len(T), 100):
        q = {k: x[a:a + 100] for k, x in V.items()}; n = len(q["loud"]); tk = m.generate(q, n); lp = m.logits(q, tk).float().log_softmax(-1).gather(2, tk[..., None])[..., 0].cpu().numpy()
        for i in range(n):
            j = judged(m.claims(tk[i]), T[a + i]); s, t = [0.], tk[i].tolist()
            for x, p in zip(t, lp[i]):
                s[-1] += float(p)
                if x == m.text.nl: break
                if x == m.text.semi: s.append(0.)
            out += [(s[min(b, len(s) - 1)], bool(ok)) for b, (_, ok) in enumerate(j)]
    return out

def g7(A, B):
    """False claims at equal recall: the arm with more true claims drops its least sure claims until both name the same number."""
    t = min(sum(o for _, o in A), sum(o for _, o in B))
    def fp(X):
        tp = f = 0
        for _, o in sorted(X, key=lambda x: -x[0]):
            if tp >= t: break
            tp += o; f += not o
        return f
    a, b = fp(A), fp(B); return dict(passed=bool(t > 0 and a > 0 and b <= .75 * a), true_claims=int(t), false_arm_A=int(a), false_arm_B=int(b), raw=dict(A=[int(sum(o for _, o in A)), int(sum(not o for _, o in A))], B=[int(sum(o for _, o in B)), int(sum(not o for _, o in B))]))

def rl_part(gpu, what, root, out, limit):
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); torch.set_num_threads(1)
        if what == "price": rl_price(root, out)
        else: rl_arm(what, root, out, Guard(limit))
    except BaseException as e: jdump(dict(error=repr(e), trace=traceback.format_exc()), os.path.join(out, f"error_{what}.json")); traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)

def run_rl():
    import multiprocessing as mp
    v = versions(); dr = earlier("dev_results.json"); d = json.load(open(dr)); root = os.path.dirname(dr)
    if not d.get("G1_dev"): raise SystemExit("stage 1 did not pass G1 on development units, so RL does not run")
    ctx = mp.get_context("fork"); mn10_file()
    def go(jobs):
        ps = [ctx.Process(target=rl_part, args=(g, w, root, OUT, GUARD.end - 300)) for g, w in jobs]
        for p in ps: p.start()
        return join_all(ps, GUARD.end - 300)
    if go([(0, "price")]) != [0]: raise SystemExit("price table failed")
    ex = go([(0, "A"), (1, "B")]); R = {a: json.load(open(f"{OUT}/arm{a}_curve.json")) for a in "AB" if os.path.exists(f"{OUT}/arm{a}_curve.json")}; res = dict(label="development units", versions=v, exit_codes=ex, arms={a: {k: r.get(k) for k in ("start", "end", "stopped")} for a, r in R.items()})
    if all("claims_dev" in r for r in R.values()) and len(R) == 2: res["G7 RL in bits"] = g7(R["A"]["claims_dev"], R["B"]["claims_dev"])
    jdump(res, os.path.join(OUT, "rl_dev.json")); log("RL", json.dumps(res, default=str)[:1500])

# ---------------------------------------------------------------------- the sealed test, once
def run_eval():
    v = versions(); dr = earlier("dev_results.json"); d = json.load(open(dr)); root = os.path.dirname(dr)
    if not d.get("complete"): raise SystemExit("development results are not complete")
    D = Data(sealed_ok=True); units = D.units("sealed"); W = weights_sha(root)
    if len(units) != 4: raise SystemExit(f"expected four sealed units, found {units}")
    if W != d["weights_sha256"] or D.sha["data"] != d["data_sha"]["data"]: raise SystemExit("checkpoints or data differ from the ones the development run recorded")
    jdump(dict(started=time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime()), data_index=D.sha, checkpoints=W, versions=v, scores_printed=False), os.path.join(OUT, "eval_start.json")); log("SEALED TEST STARTS. Hashes are in eval_start.json")
    pool = workers(4); dev = device(); ear = Ear(dev); ms = load_models(root, dev); bar, calib = d["model_bar"], d["calib"]; final = dict(label="sealed test, unit 06, run once", versions=v, data_sha=D.sha, weights_sha256=W, model_bar=bar, dev_gates={k: g["passed"] for k, g in d["gates"].items()})
    for snr, draws in (("6", 2000), ("0", 2000)):
        if snr == "0" and GUARD.left() < 900: final["0 dB"] = "not run: out of time"; break
        rs = [battery(D, u, snr, SIZES, ms, ear, pool, ((u[0], "04"), "base"), os.path.join(TMP, "battery")) for u in units]; N = all_numbers(lean(rs), [calib] * 4, draws, pool); rep = report(N, bar, final["label"]); save_answers(rs, os.path.join(OUT, f"sealed_answers_{snr}dB.jsonl.gz"))
        if snr == "6":
            final.update(rep); note_steps(final["gates"], d.get("training")); jdump(final, os.path.join(OUT, "sealed_results.json")); e = json.load(open(os.path.join(OUT, "eval_start.json"))); e["scores_printed"] = True; jdump(e, os.path.join(OUT, "eval_start.json"))
            card(final, OUT); plots(final, OUT); log("SEALED GATES", json.dumps({k: g["passed"] for k, g in final["gates"].items()}))
        else: final["0 dB"] = rep
        jdump(final, os.path.join(OUT, "sealed_results.json"))

# ---------------------------------------------------------------------- card and plots
def card(r, out):
    """Section 11 wording, filled from the JSON. A person still has to read it."""
    G, P = r["gates"], r["pooled"]; H = P["hearing"]; ok = lambda k: next((g["passed"] for n, g in G.items() if n.startswith(k)), None); p = lambda x: f"{100 * x['value']:.0f}%" + (f" ({100 * x['lo']:.0f} to {100 * x['hi']:.0f})" if "lo" in x else ""); g3 = next((g for n, g in G.items() if n.startswith("G3")), None); L = [f"# Deze-1 v0: {r['label']}", ""]
    say = []
    if ok("G1") is False: say.append("This run did not produce a working listener. Here are the settings and curves.")
    elif all(ok(k) for k in ("G1", "G2", "G3", "G4")):
        say.append(f"Deze-1 v0 is a 135M-parameter language model that compares a machine with its own healthy sound. On four factory units it had not heard, it named {p(g3['recall'])} of added changes at {p(g3['false_alarms'])} false alarms. Tuned hand-written rules named {p(g3['rival_recall'])}. Swapping the audio cut F1 from {H['f1']['value']:.2f} to {H['cur_swap f1']['value']:.2f}. The changes were added by us. It does not name causes. It has not been tested in the field.")
    elif ok("G1") and g3 and not ok("G3"):
        say.append(f"The model hears, and hand-written rules still win: {p(g3['rival_recall'])} against {p(g3['recall'])}. This is the gap to close." if g3["difference"]["value"] < 0 else f"The model hears. It named {p(g3['recall'])} against {p(g3['rival_recall'])} for hand-written rules, which misses the pass line we fixed.")
    if ok("G2") is False: say.append("The model describes today's sound and largely ignores the healthy baseline.")
    if ok("G5") is False: say.append("A small network with no language did as well. So far the language model adds wording only.")
    if ok("G6") is False: say.append("Pricing claims by how rare they are on healthy clips did not help here.")
    L += say + ["", "| Gate | Result |", "|---|---|"] + [f"| {k} | {'pass' if g['passed'] else 'FAIL'} |" for k, g in G.items()] + ["", "| Contestant | Claim F1 | Recall, flat bar | Recall, priced bar | False alarms, flat | False alarms, priced | Bits | Real-fault AUC, flat |", "|---|---|---|---|---|---|---|---|"]
    for k, q in P.items():
        f = lambda a, pc=True: "" if a not in q else p(q[a]) if pc else f"{q[a]['value']:.2f}" + (f" ({q[a]['lo']:.2f} to {q[a]['hi']:.2f})" if "lo" in q[a] else ""); nm = "recall" if k not in ("spectral rule", "mn10 distance") else ""
        L.append(f"| {k} | {f('f1', False)} | {f('flat ' + nm) if nm else ''} | {f('priced ' + nm) if nm else ''} | {f('flat false alarms')} | {f('priced false alarms')} | {f('bits', False)} | {f('flat fault AUC', False)} |")
    if g3: L += ["", f"Hearing model, {g3['model_bar']} bar, without the one-strongest-claim fallback: {p(g3['recall_no_fallback'])} of single changes named."]
    L += ["", f"Reaction to our own editing, flat bar: {p(H['flat spoke on sham'])} on maker A's sham, which is trained; {p(H['flat spoke on sham_b'])} on maker B's resampler round trip, which is not."]
    g5 = next((g for n, g in G.items() if n.startswith("G5")), {})
    if g5.get("unequal_training"): L += ["", f"UNEQUAL TRAINING behind G5: hearing {g5['steps']['hearing']} steps, no-language {g5['steps']['nolang']} steps."]
    L += ["", "Always true of this run:", "- The English is templated. AI helped write the wordings.", "- One training corpus, MIMII 2019 (CC BY-SA 4.0). The test units are unheard units of machine types seen in training.", "- Healthy and faulty clips may come from different sessions.", "- Both change-makers are ours, and so is the hand-written rival.", "- Held to 10% false alarms, the rival is weak: in a pilot it named 0 to 94% of changes, by kind, and mostly under 30% of faint ones.",
          "- The 10% bar assumes healthy clips are exchangeable. Moved phones and other days break that.", "- Speed changes are left out of recall at 10% and reported apart.", "- The ear is EfficientAT mn10 (MIT code, weights trained on AudioSet). The base language model is SmolLM2-135M-Instruct (Apache 2.0). The standing of their upstream training data is unchecked.", "- Four units support no claim about machines in general."]
    open(os.path.join(out, "card_numbers.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

def plots(r, out):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        g3 = next((g for n, g in r["gates"].items() if n.startswith("G3")), None); bar = g3["model_bar"] if g3 else "flat"; rv, rb = g3["rival"].rsplit(", ", 1) if g3 else (None, None); D = r["detail"]; mean = lambda f: np.nanmean([f(d) for d in D.values()], 0); c1, c2, c3, c4 = "#1b6ca8", "#c8553d", "#8a8a8a", "#5b8c5a"; foot = r["label"] + ", changes added by us"
        fig, ax = plt.subplots(figsize=(6, 4)); x = np.arange(5)
        for nm, b, c in (("hearing", bar, c1), (rv, rb, c2), ("nolang", "flat", c4)):
            if nm in r["pooled"]: ax.plot(x, 100 * mean(lambda d: np.array(d[nm][b]["recall_by_strength"], float)), "o-", color=c, label=f"{nm} ({b} bar)")
        ax.set_xticks(x, ["faint", "", "middle", "", "obvious"]); ax.set_ylabel("single changes named, %"); ax.set_ylim(0, 100); ax.set_title("Named changes against strength, 10% bar"); ax.legend(frameon=False); ax.set_xlabel(foot, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, "plot_strength.png"), dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 4)); e = [list(d["hearing"][bar]["listening"].values()) for d in D.values()]; k = min(map(len, e)); mi = [a["minutes"] for a in e[0][:k]]; m = np.mean([[a["mean"] for a in q[:k]] for q in e], 0); s = np.mean([[a["sd"] for a in q[:k]] for q in e], 0)
        ax.errorbar(mi, 100 * m, 100 * s, fmt="o-", color=c1, capsize=3, label="measured, mean and spread"); ax.plot(mi, [100 * a["provable"] for a in e[0][:k]], "--", color=c3, label="lowest rate provable"); ax.set_xlabel("minutes of healthy sound heard\n" + foot); ax.set_ylabel("false alarms on healthy clips, %"); ax.set_title("How long must it listen?"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(out, "plot_listening.png"), dpi=140); plt.close(fig)
        P = r["pooled"]; bars = [(n, P[k][a]) for n, k, a in (("hearing", "hearing", "f1"), ("other audio", "hearing", "cur_swap f1"), ("other baseline", "hearing", "base_swap f1"), ("blind", "blind", "f1"), ("no language", "nolang", "f1"), ("verifier", "verifier", "f1")) if k in P and a in P[k]]
        fig, ax = plt.subplots(figsize=(6, 4)); y = [b["value"] for _, b in bars]; err = np.abs(np.array([[b["value"] - b.get("lo", b["value"]), b.get("hi", b["value"]) - b["value"]] for _, b in bars]).T); ax.bar([n for n, _ in bars], y, yerr=err, color=[c1, "#9cc3dd", "#9cc3dd", c3, c4, c2][:len(bars)], capsize=3); ax.set_ylabel("claim F1, no bar"); ax.set_title("Does it hear, and does it compare?"); ax.tick_params(axis="x", labelsize=8); ax.set_xlabel(foot, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, "plot_controls.png"), dpi=140); plt.close(fig)
    except Exception as e: log("plots failed", repr(e))

def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True); log("run", RUN, "python", sys.version.split()[0], "numpy", np.__version__, "cpus", os.cpu_count())
    runs = dict(data=lambda: run_data(False), data_sealed=lambda: run_data(True), cpucheck=run_cpucheck, smoke=run_smoke, train=run_train, devtest=run_devtest, rl=run_rl, eval=run_eval)
    if RUN not in runs: raise SystemExit(f"unknown run {RUN}")
    runs[RUN](); log("finished", RUN)
if __name__ == "__main__": main()
