"""Lays out the helper files that deze_v0.py imports.

deze_v0.py is published byte for byte, and outside Kaggle it starts with `import push; push.write_lib(folder)`.
This small module answers that call. It pushes nothing. The original module of this name also sent the runs to Kaggle.
"""
import gzip, os

HERE = os.path.dirname(os.path.abspath(__file__))
NET = ("models/preprocess.py", "models/mn/model.py", "models/mn/block_types.py", "models/mn/utils.py", "models/mn/attention_pooling.py", "LICENSE")
STUB = b"def NAME_TO_WIDTH(name): return 1.0  # stub: the real file only adds label tables\n"
NO_SPEC = b"The spec is not published. Its SHA-256 is in the Injini README. Runs made from this repo record the hash of this note instead.\n"


def _read(*places):
    """The first of these files that exists: lib/ beside this file, or the rest of the Injini repo."""
    for p in places:
        if os.path.exists(p):
            with open(p, "rb") as f: return f.read()
    raise SystemExit("helper file missing: " + places[-1])


def lib_files():
    here = lambda *p: os.path.join(HERE, *p)
    f = {"deze_v0_core.py": _read(here("deze_v0_core.py")), "mel_basis.npy": _read(here("mel_basis.npy")),
         "deze_verify.py": _read(here("lib", "deze_verify.py"), here("..", "src", "deze_verify.py")),
         "efficientat/helpers/utils.py": STUB, "BASELINE_SPEC.md": NO_SPEC}
    for n in NET: f["efficientat/" + n] = _read(here("lib", "efficientat", n), here("..", "vendor_efficientat", n))
    z = here("zenodo_crc.json.gz")                                   # only the two data runs read it
    if os.path.exists(z): f["zenodo_crc.json"] = gzip.decompress(_read(z))
    return f


def write_lib(root):
    for n, b in lib_files().items():
        p = os.path.join(root, n); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f: f.write(b)
