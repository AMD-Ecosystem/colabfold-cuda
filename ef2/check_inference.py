"""Single-GPU integration checks. Run after build.sh ef2, with NumPy installed."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from served import served, split, weights

BIN = str(ROOT / "cf-ef2")
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
INPUT = f"--sequence={SEQ[:40]}:{SEQ[40:]}"
FLAGS = ["--steps=8", "--passes=2", "--seed=7"]
EXPORT = ["--distogram-logits", "--confidence-arrays"]


def run(work, *args, error=None):
    result = subprocess.run([BIN, *args], cwd=work, text=True, capture_output=True, timeout=240)
    if error:
        assert result.returncode and error in result.stderr, (args, result.stderr)
    elif result.returncode:
        raise RuntimeError(f"{args}: {result.stdout}\n{result.stderr}")


def arrays(work):
    (work / "plain").mkdir()
    run(work, INPUT, *FLAGS, "--out=plain/export.cif")
    assert not list(work.rglob("*.npy"))
    run(work, INPUT, *FLAGS, *EXPORT, "--lm-mask-pct=0", "--frames=frames", "--out=export.cif")
    for suffix in (".cif", "_confidences.json", "_summary_confidences.json"):
        assert (work / ("plain/export" + suffix)).read_bytes() == (work / ("export" + suffix)).read_bytes(), suffix
    n = len(SEQ)
    conf = json.loads((work / "plain/export_confidences.json").read_text())
    summary = json.loads((work / "plain/export_summary_confidences.json").read_text())

    def load(name, shape):
        a = np.load(work / f"export_{name}.npy")
        assert a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), name
        return a

    np.testing.assert_allclose(load("plddt", (n,)) * 100, conf["token_plddts"], atol=0.0051)
    np.testing.assert_allclose(load("pae", (n, n)), conf["pae"], atol=0.0051)
    for key in ("ptm", "iptm"):
        np.testing.assert_allclose(load(key, ()), summary[key], atol=0.000051)
    pairs = load("pair_chains_iptm", (2, 2))
    assert np.all((pairs >= 0) & (pairs <= 1))
    # With two chains the best off-diagonal anchor gives the global ipTM.
    np.testing.assert_allclose(max(pairs[0, 1], pairs[1, 0]), load("iptm", ()), atol=1e-6)
    logits = load("distogram_logits", (n, n, 128))
    mass = np.exp(logits - logits.max(axis=-1, keepdims=True))
    contacts = mass[:, :, :15].sum(axis=-1) / mass.sum(axis=-1)  # 128 bins, centres below 8 A
    np.testing.assert_allclose(contacts, conf["contact_probs"], atol=0.0051)
    frame = np.fromfile(work / "frames/contacts-00-of-01.u8", np.uint8).reshape(n, n)
    np.testing.assert_allclose(frame / 255, contacts, atol=1 / 255)


def resident(work):
    trunk, tower = weights("ef2-fast-600m")
    server = [BIN, "-", f"--fold-bundle={trunk}", f"--esmc-bundle={tower}", "--fast", "--warm=96,800"]
    inputs, _ = split([INPUT])
    feat = [str(ROOT / "cpp/featurise/ef2-featurise"), "{dir}", f"--fold-bundle={trunk}", *inputs]
    cases = []
    for name, extra in [("base", []), ("masked", ["--lm-mask-pct=0.5", *EXPORT])]:
        out = work / (name + ".pdb")
        run(work, INPUT, *FLAGS, *extra, f"--out={out}")
        cases.append((name, feat, FLAGS + extra, str(out)))
    assert (work / "base.pdb").read_bytes() != (work / "masked.pdb").read_bytes()
    problems = served("ef2", server, cases, str(work))
    assert not problems, problems
    files = work / "served-ef2"
    assert not list(files.glob("base-*.npy"))
    assert len(list(files.glob("masked-1_*.npy"))) == 6


def batch(work):
    (work / "jobs").write_text(f"first.pdb {INPUT}\nsecond.pdb --sequence={SEQ}\n")
    run(work, "--batch=jobs", *FLAGS, "--confidence-arrays")
    for stem, chains in [("first", 2), ("second", 1)]:
        assert np.load(work / f"{stem}_pair_chains_iptm.npy").shape == (chains, chains)
        assert not (work / f"{stem}_distogram_logits.npy").exists()
    assert np.load(work / "second_iptm.npy") == 0
    np.testing.assert_allclose(np.load(work / "second_pair_chains_iptm.npy")[0, 0],
                               np.load(work / "second_ptm.npy"), atol=1e-6)


def full(work):
    msa = work / "query.a3m"
    msa.write_text(f">q\n{SEQ}\n>r\n{SEQ[::-1]}\n>s\n{SEQ[1:]}A\n")
    args = ["--model=ef2", f"--sequence={SEQ}", f"--a3m={msa}", *FLAGS, "--distogram-logits"]
    for name, extra in [("default", []), ("explicit", ["--lm-dropout=0.3", "--msa-max-depth=1024",
                                                       "--msa-column-mask-rate=0.1"]),
                        ("depth", ["--msa-max-depth=2"]), ("columns", ["--msa-column-mask-rate=1"]),
                        ("dropout", ["--lm-dropout=0"])]:
        run(work, *args, *extra, f"--out={name}.pdb")
        data = np.load(work / f"{name}_distogram_logits.npy")
        assert data.shape == (len(SEQ), len(SEQ), 64) and np.isfinite(data).all()
        if name == "default":
            reference = data
        else:
            assert np.array_equal(reference, data) == (name == "explicit"), name

    # Cross the 512 x 512 projection chunk boundary and check both ends.
    seq = SEQ * 8
    run(work, "--model=ef2", f"--sequence={seq}", *FLAGS, *EXPORT, "--out=large.pdb")
    logits = np.load(work / "large_distogram_logits.npy", mmap_mode="r")
    assert logits.shape == (len(seq), len(seq), 64)
    contacts = np.asarray(json.loads((work / "large_confidences.json").read_text())["contact_probs"])
    for i in (0, -1):
        mass = np.exp(logits[i] - logits[i].max(axis=-1, keepdims=True))
        np.testing.assert_allclose(mass[:, :19].sum(axis=-1) / mass.sum(axis=-1), contacts[i], atol=0.0051)
    np.testing.assert_allclose(np.load(work / "large_pair_chains_iptm.npy")[0, 0],
                               np.load(work / "large_ptm.npy"), atol=1e-6)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for flag in ("--lm-mask-pct=nan", "--lm-dropout=-1", "--msa-column-mask-rate=1.1",
                     "--lm-mask-pct=0.1x", "--msa-max-depth=0", "--msa-max-depth=3.5", "--msa-max-depth=9999999999"):
            run(work, "-", flag, error=flag.split("=")[0] + " requires")
        run(work, INPUT, "--msa-max-depth=2", error="MSA encoder")
        arrays(work)
        resident(work)
        batch(work)
        if "--full" in sys.argv:
            full(work)
    print("ESMFold2 inference checks passed")
