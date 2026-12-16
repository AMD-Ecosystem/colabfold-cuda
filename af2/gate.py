"""The native AlphaFold 2's regression gate, three arms:

  folds    - real targets through ./cf-af2 (--fast), scored against the deposited structure
             (af3/score.py: CA RMSD after superposition, the chain check). Each case's
             signature (CA RMSD, mean pLDDT, pTM) is held to gate-baseline.json.
  oracles  - every af2/data-*/ that carries an oracle/ (oracle.py: af3-any-model's JAX AF2 on
             the same features), run in float32 and in --fast: the pair after the first Evoformer block,
             the pair after the stack and the atoms, held to ORACLE_BOUND (below: what each reads, and why
             the undetermined 1BRS has its own). The data directories are gitignored and built by hand
             (export_input.mjs + oracle.py), so this arm checks what this machine has.
  served   - the fold cases again on one resident server a model, as the worker runs it (served.py), each
             held to its own cold fold: what a fresh process cannot see (state one job leaves the next).

    python3 af2/gate.py                 # both arms against the baseline
    python3 af2/gate.py --write         # re-record the fold baseline
    python3 af2/gate.py --only=folds    # one arm (or a case name)
    python3 af2/gate.py --tmp=<dir>     # its folds' files there (default /tmp/af2-gate)

A baseline is this machine's: a fold does not reproduce to the digit on another GPU.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIX = os.path.join(REPO, "fixtures")
BASELINE = os.path.join(HERE, "gate-baseline.json")
def tmp_dir(default):
    """--tmp=<dir>: where the gate's folds write their files (default: a fixed directory under /tmp)."""
    named = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--tmp=")]
    if any(a == "--tmp" for a in sys.argv) or (named and not named[-1]):
        sys.exit("--tmp= names a directory: --tmp=<dir>")
    return named[-1] if named else default


TMP = tmp_dir("/tmp/af2-gate")
# On a Mac the same cases fold through colabfold-metal's ./cf-af2 (this file is the same in both repositories),
# held to this chip's own baseline (gate_baseline.py) with the A100's printed beside it
METAL = sys.platform == "darwin"
if METAL:
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    A100, BASELINE = BASELINE, gate_baseline.baseline(HERE, write="--write" in sys.argv)
    TMP = tmp_dir("/tmp/metal-native-af2-gate")
else:   # (this card's own baseline, else the A100's: gate_baseline.py cuda_baseline)
    sys.path.insert(0, REPO)
    import gate_baseline  # noqa: E402
    BASELINE = gate_baseline.cuda_baseline(HERE, write="--write" in sys.argv)
SEQ_6MRR = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
# RMSD may move 0.05 A or 1% of itself, whichever is more: the no-template arms are unfolded answers
# (17-22 A), whose RMSD swings a twentieth of an angstrom with an f16 path's rounding; pLDDT 0.5 points
TOL_RMSD, TOL_RMSD_REL, TOL_PLDDT, TOL_PTM = 0.05, 0.01, 0.5, 0.01
# (atoms, the Evoformer's pair after the stack, its pair after block 0), relRMS against the reference after one
# pass. Block 0 is the seam a kernel change reaches before 47 more blocks can amplify it, so it is held to the same
# bound on every input. Measured on an A100 (2026-11-16): float32 atoms 3e-7..2e-5, pair 2.6e-7..1.2e-5 (the
# template torsions), block 0 2.5e-7..2.6e-6; --fast on the three determined inputs atoms 1.7e-3..2.4e-3, pair
# 6.5e-4..1.4e-3, block 0 5.7e-4..1.1e-3.
ORACLE_BOUND = {"f32": (1e-4, 1e-4, 1e-5), "fast": (2e-2, 5e-3, 2e-3)}
# 1BRS from its two sequences alone is UNDETERMINED (pLDDT 36, 17-19 A from the crystal), and the reference itself
# is unstable there: one bf16 rounding of the pair before the Evoformer, everything else float32, GROWS to 2.8e-3
# on its pair and 1.6e-2 on its atoms (the three determined inputs damp the same rounding to 3e-4..7e-4 and
# 1e-4..1.2e-3), and moves the fold 0.26 A (CA, superposed) - in barstar's 57-64, where the --fast fold differs
# from the float32 one (0.40 A; both 18.9 / 18.8 A from the crystal, pLDDT 36.55 both). So its --fast figures are a
# draw from that noise, not a measure of the arithmetic: a same-precision change of cuBLAS tile for the triangle
# contraction (c57ef1b) moved its pair 3.5e-3 -> 5.0e-3, and f16 accumulation (ffaaf69) moved it back to 4.2e-3
# while its atoms went 1.4e-2 -> 2.2e-2. Its block-0 pair (8.6e-4) is held to the common bound above; its
# whole-pass pair and atoms to twice the largest draw seen (dev/af2.md, "Gate").
ORACLE_BOUND_CASE = {("data-1brs", "fast"): (5e-2, 1e-2, 2e-3)}
MULTIMER = "model_1_multimer_v3"


def chain_sequence(pdb, chain):
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}
    seen, out = set(), ""
    for line in open(pdb):
        if line.startswith(("ATOM", "HETATM")) and line[12:16] == " CA " and line[21] == chain:
            key = line[22:27]
            if key in seen:
                continue
            seen.add(key)
            out += three.get(line[17:20], "X")
    return out


def fold_cases():
    c6mrr, c5caj, c1brs = (os.path.join(FIX, f"{t}-crystal.pdb") for t in ("6mrr", "5caj", "1brs"))
    s5caj = chain_sequence(c5caj, "A")
    a, d = chain_sequence(c1brs, "A"), chain_sequence(c1brs, "D")
    out = [
        ("6mrr", [f"--sequence={SEQ_6MRR}"], [c6mrr]),
        # a template must MOVE the fold: 5CAJ is ~20 A from its sequence alone (both arms run)
        ("5caj-seq", [f"--sequence={s5caj}", "--recycles=0"], [c5caj, "A"]),
        ("5caj-template", [f"--sequence={s5caj}", f"--template={c5caj}:A", "--recycles=0"], [c5caj, "A"]),
        ("1brs-multimer", [f"--sequence={a}:{d}", f"--model={MULTIMER}"], [c1brs, "A,D"]),
        ("1brs-multimer-template", [f"--sequence={a}:{d}", f"--model={MULTIMER}", f"--template={c1brs}:A+D"],
         [c1brs, "A,D"]),
        # the MONOMER on a complex, where nearly every pair is across chains: a cross-chain pair took the multimer's
        # relpos row, which a monomer's projection has as zeros, and the single-sequence alignment was one joined row
        # where ColabFold gives each copy its own - twelve copies read pLDDT 50, then 69 with the relpos fixed, and
        # 79 with the rows, where ColabFold reads 81 (chain A scored; the pLDDT is what moves)
        ("6mrr-x12-monomer", [f"--sequence={':'.join([SEQ_6MRR] * 12)}"], [c6mrr]),
    ]
    a3m = os.path.join(FIX, "5caj-a.a3m")   # checked in: when it lived in the ignored oracle-dumps/ and went
    # missing, this case was skipped in silence - and that is how a scratch-sharing bug that cost 10 pLDDT on a deep
    # alignment passed this gate (af3.cu, SHARED_NESTED)
    # the MSA and extra stacks at depth (512 + 1024 of 7907 rows)
    out.append(("5caj-msa", [f"--sequence={s5caj}", f"--a3m={a3m}"], [c5caj, "A"]))
    return out


def run_fold(name, inputs, ref):
    os.makedirs(TMP, exist_ok=True)
    pdb = os.path.join(TMP, name + ".pdb")
    if os.path.exists(pdb):
        os.remove(pdb)
    p = subprocess.run([os.path.join(REPO, "cf-af2"), f"--out={pdb}", *inputs], capture_output=True, text=True)
    text = p.stdout + p.stderr
    # the FINAL line (each pass prints its own "  pass k/n: mean pLDDT ..." first, and the first of those is not the fold)
    m = re.search(r"^mean pLDDT ([\d.]+)\s+pTM (\S+)", text, re.M)
    if p.returncode or not m or not os.path.exists(pdb):
        return {"error": text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"}
    if not re.fullmatch(r"\d+(?:\.\d+)?", m.group(2)):
        return {"error": f"invalid pTM {m.group(2)}"}
    s = subprocess.run([sys.executable, os.path.join(REPO, "af3", "score.py"), pdb, *ref],
                       capture_output=True, text=True)
    r = re.search(r"CA RMSD ([\d.]+) A", s.stdout)
    if not r:
        return {"error": "unscored: " + (s.stdout + s.stderr).strip().splitlines()[-1]}
    timing = re.search(r"passes, ([\d.]+) ms", text)
    return {"rmsd": float(r.group(1)), "plddt": float(m.group(1)), "ptm": m.group(2),
            "ms": float(timing.group(1)) if timing else None}


def oracle_cases():
    out = []
    for entry in sorted(os.listdir(HERE)):
        data = os.path.join(HERE, entry)
        if not entry.startswith("data-") or not os.path.isfile(os.path.join(data, "oracle", "model.idx")):
            continue
        meta = open(os.path.join(data, "oracle", "model.idx")).read()
        passes = len(set(re.findall(r"o/pass(\d+)/", meta))) or 1
        out.append((entry, data, passes))
    return out


def run_oracle(data, passes, weights, fast):
    cmd = [os.path.join(REPO, "cf-af2"), data, f"--weights={weights}", f"--oracle={data}/oracle",
           f"--recycles={passes - 1}", f"--out={TMP}/oracle.pdb"] + (["--fast"] if fast else ["--exact"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    text = p.stdout + p.stderr
    worst = [float(v) for v in re.findall(r"atom37 positions\s+relRMS ([\d.e+-]+)", text)]
    pair = [float(v) for v in re.findall(r"evoformer pair\s+relRMS ([\d.e+-]+)", text)]
    block0 = [float(v) for v in re.findall(r"evoformer block 0 pair\s+relRMS ([\d.e+-]+)", text)]
    if p.returncode or not worst or not pair or not block0:
        return None, text.strip().splitlines()[-1] if text.strip() else f"exit {p.returncode}"
    return (max(worst), max(pair), max(block0)), None


def main():
    write = "--write" in sys.argv
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    base = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    if METAL and os.path.exists(A100):
        a100 = json.load(open(A100))
        print("A100 baseline: " + ", ".join(f"{k} {v.get('rmsd')} / {v.get('plddt')}" for k, v in sorted(a100.items())))
    failed = 0
    if not only or "folds" in only or any(c[0] in only for c in fold_cases()):
        for name, inputs, ref in fold_cases():
            if only and "folds" not in only and name not in only:
                continue
            got, want = run_fold(name, inputs, ref), base.get(name)
            verdict = "recorded" if write else "NEW (no baseline)"
            if "error" in got:
                verdict, failed = "FAILED: " + got["error"], failed + 1
            elif want and not write:
                ok = abs(got["plddt"] - want["plddt"]) <= TOL_PLDDT and got["rmsd"] is not None \
                    and abs(got["rmsd"] - want["rmsd"]) <= max(TOL_RMSD, (0.1 if METAL and want["plddt"] < 50 else TOL_RMSD_REL) * want["rmsd"])
                # Compare the absolute pTM change at the four decimals printed by the binary.
                ok = ok and round(abs(float(got["ptm"]) - float(want["ptm"])), 4) <= TOL_PTM
                verdict = ("ok" if ok else "MOVED") + f" (baseline {json.dumps(want)})"
                failed += not ok
            if write and "error" not in got:
                base[name] = {k: got[k] for k in ("rmsd", "plddt", "ptm")}
            body = "" if "error" in got else \
                f"RMSD {got['rmsd']:.3f} A  pLDDT {got['plddt']:6.2f}  pTM {got['ptm']:>6s}  {got['ms']:7.1f} ms  "
            print(f"{name:24s} {body}{verdict}", flush=True)
    if not only or "oracles" in only:
        cases = oracle_cases()
        if only and not cases:
            print("No af2/data-*/oracle/model.idx found. No oracle comparisons ran. "
                  "For export options, run python3 af2/oracle.py --help in your af3-any-model environment.")
            failed += 1
        for name, data, passes in cases:
            weights = os.path.join(HERE, "weights-" + read_model(data))
            for arm, fast in (("f32", False), ("fast", True)):
                worst, error = run_oracle(data, passes, weights, fast)
                if error:
                    print(f"{name + ' ' + arm:24s} FAILED: {error}"); failed += 1; continue
                (atoms, pair, block0) = worst
                atomBound, pairBound, block0Bound = ORACLE_BOUND_CASE.get((name, arm), ORACLE_BOUND[arm])
                ok = atoms <= atomBound and pair <= pairBound and block0 <= block0Bound
                failed += not ok
                print(f"{name + ' ' + arm:24s} atoms {atoms:.2e} (bound {atomBound:.0e})  pair {pair:.2e} (bound "
                      f"{pairBound:.0e})  block 0 {block0:.2e} (bound {block0Bound:.0e})  "
                      f"{passes} pass{'es' if passes > 1 else ''}  {'ok' if ok else 'FAILED'}", flush=True)
    if not only or "served" in only:
        failed += served_arm()
    if write:
        json.dump(base, open(BASELINE, "w"), indent=1, sort_keys=True)
        print(f"wrote {BASELINE}")
    if failed:
        print(f"{failed} case(s) failed")
        sys.exit(1)


def served_arm():
    """The fold cases again on one resident server a model, as python/localfold/worker.py runs it (--fast, the
    --warm=64,8,8,0 warm-up), each held to its own cold fold above (served.py). This is the arm that sees a
    warm-up then a template fold (1a3b313b: pTM 0.0000)."""
    sys.path.insert(0, os.path.dirname(HERE))
    from served import served, split, weights
    by_model = {}
    for name, inputs, _ in fold_cases():
        model = next((f.split("=", 1)[1] for f in inputs if f.startswith("--model=")), "model_1_ptm")
        by_model.setdefault(model, []).append((name, inputs))
    problems = []
    for model, cases in by_model.items():
        dirs = weights(model)
        server = [os.path.join(REPO, "cf-af2"), "-", f"--bundle={dirs[0]}", "--fast",
                  *([f"--delta={dirs[1]}"] if len(dirs) > 1 else []), "--warm=64,8,8,0"]
        jobs = []
        for name, inputs in cases:
            featurise, fold = split(inputs)
            # (--recycles both reads; --seed is the alignment's, the featuriser's alone: standalone.cpp's af2)
            jobs.append((name, [os.path.join(REPO, "cpp", "featurise", "af2-featurise"), "{dir}",
                                f"--bundle={dirs[0]}", *featurise],
                         [f for f in fold if not f.startswith("--seed=")], os.path.join(TMP, name + ".pdb")))
        print(f"served on one {model} server:", flush=True)
        problems += served("af2", server, jobs, TMP)
    for p in problems:
        print(f"{'served':24s} FAILED: {p}", flush=True)
    print(f"{'served':24s} " + ("ok" if not problems else f"{len(problems)} problem(s)"), flush=True)
    return len(problems)


def read_model(data):
    """The parameter set an input was exported for (export_input.mjs records it as meta/model)."""
    for line in open(os.path.join(data, "model.idx")):
        if line.startswith("m meta/model "):
            return line.split()[2]
    sys.exit(f"{data}: no meta/model - re-export it with cpp/featurise/af2-featurise")


if __name__ == "__main__":
    main()
