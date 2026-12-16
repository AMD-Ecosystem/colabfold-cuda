"""The shared-scratch proof (af3/src/common.cuh, SHARED SCRATCH) for AF2: its gate's fold cases through TEST builds of
cf-af2 compiled with -DLF_SCRATCH_PROOF (build.sh --define=), cold and on a resident server, held atom for atom to
the unshared control build.

  mode 0   the unshared control (no buffer takes a slot)
  mode 1   the scribble: every slot filled at each change of family
  mode 2   the scribble with every family buffer over 64 KB shared (a long fold's sharing on a short one)
  ship     the shipped build (no define): sharing without the scribble

A family's large buffer that outlives its family's turn reads the scribble's bytes, and the fold moves. Served, the
cases run in the gate's order (and its first again) and in the order that exposed 5476ba9 (an 816-residue job, the
deep alignment, the 816-residue job again): a resident server keeps each buffer's slot from whichever job first made
it large. Folds are compared by their ATOM records' bytes - coordinates and pLDDT - so "identical" means bit-identical.
Run where the path under proof runs: the FP8 path only on sm_89 and newer (an L4, an RTX PRO 6000).

    python3 dev/scratch_proof.py                        # build 0, 1, 2 and ship, fold, compare
    python3 dev/scratch_proof.py --modes=0,1 --no-build # binaries already at <tmp>/cf-af2.<mode>
    python3 dev/scratch_proof.py --only=5caj-msa,6mrr   # some cases (the served orders keep only these)
    python3 dev/scratch_proof.py --tmp=<dir>            # default /tmp/af2-scratch-proof

Leaves cf-af2 as the shipped build when it built one (it builds 'ship' last).
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "af2"))
import gate  # noqa: E402  (the AF2 gate's fold cases)
from served import split, weights  # noqa: E402


def arg(name, default):
    got = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")]
    return got[-1] if got else default


TMP = arg("tmp", "/tmp/af2-scratch-proof")
MODES = arg("modes", "0,1,2,ship").split(",")
ONLY = arg("only", "")
ONLY = set(ONLY.split(",")) if ONLY else None
BUILD = "--no-build" not in sys.argv
REPEAT = "--repeat" in sys.argv     # the control twice: is a fold even deterministic here?


def binary(mode):
    return os.path.join(TMP, f"cf-af2.{mode}")


def build(mode):
    flags = [] if mode == "ship" else [f"--define=LF_SCRATCH_PROOF={mode}"]
    t = time.time()
    p = subprocess.run(["bash", os.path.join(REPO, "build.sh"), "af2", *flags], cwd=REPO, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"build {mode} failed: {(p.stdout + p.stderr)[-2000:]}")
    shutil.copy2(os.path.join(REPO, "cf-af2"), binary(mode))
    print(f"built mode {mode} in {time.time() - t:.0f} s", flush=True)


def atom_lines(pdb):
    return [line for line in open(pdb) if line.startswith(("ATOM", "HETATM"))]


def cold(mode, run, name, inputs):
    """`run` names the output directory: the mode, or the control's repeat."""
    out = os.path.join(TMP, run, "cold", name + ".pdb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    t = time.time()
    p = subprocess.run([binary(mode), f"--out={out}", *inputs], cwd=REPO, capture_output=True, text=True)
    with open(out[:-4] + ".log", "w") as f:     # (a -DLF_SCRIBBLE_LOG build's slot map is in it)
        f.write(p.stdout + p.stderr)
    if p.returncode or not os.path.exists(out):
        return None, f"exit {p.returncode}: {(p.stdout + p.stderr).strip()[-400:]}"
    return out, f"{time.time() - t:.1f} s"


def served_run(mode, run, model, order, tag):
    """One resident server (the gate's served arm's flags) folding `order` [(name, inputs)] back to back: their PDBs."""
    root = os.path.join(TMP, run, f"served-{tag}")
    shutil.rmtree(root, ignore_errors=True)
    jobs = os.path.join(root, "jobs")
    os.makedirs(jobs)
    dirs = weights(model)
    for name, inputs in {n: i for n, i in order}.items():
        featurise, _ = split(inputs)
        p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "af2-featurise"), os.path.join(root, name),
                            f"--weights={dirs[0]}", *featurise], cwd=REPO, capture_output=True, text=True)
        if p.returncode:
            return None, f"featurising {name}: {(p.stdout + p.stderr)[-300:]}"
    server = [binary(mode), "-", f"--weights={dirs[0]}", "--fast",
              "--warm=64,8,8,0", f"--serve={jobs}"]
    log = open(os.path.join(root, "server.log"), "w")
    proc = subprocess.Popen(server, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    outs = []
    try:
        while "serving" not in open(log.name).read():
            if proc.poll() is not None:
                return None, "server exited: " + open(log.name).read()[-400:]
            time.sleep(0.05)
        for k, (name, inputs) in enumerate(order):
            _, fold = split(inputs)
            out = os.path.join(root, f"{k:02d}-{name}.pdb")
            job = os.path.join(jobs, f"{k:03d}")
            with open(job + ".tmp", "w") as f:
                f.write("\n".join([os.path.join(root, name), f"--out={out}",
                                   *[x for x in fold if not x.startswith("--seed=")]]) + "\n")
            os.rename(job + ".tmp", job + ".job")
            while not os.path.exists(job + ".done"):
                if proc.poll() is not None:
                    return None, f"server died at {name} (#{k + 1}): " + open(log.name).read()[-400:]
                time.sleep(0.01)
            code = int(open(job + ".done").read())
            if code or not os.path.exists(out):
                return None, f"{name} (#{k + 1}) exit {code}: " + open(job + ".log").read()[-300:]
            outs.append((f"#{k + 1} {name}", out))
    finally:
        if proc.poll() is None:
            with open(os.path.join(jobs, "~quit.tmp"), "w") as f:
                f.write("quit\n")
            os.rename(os.path.join(jobs, "~quit.tmp"), os.path.join(jobs, "~quit.job"))
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()
    return outs, None


def main():
    os.makedirs(TMP, exist_ok=True)
    if BUILD:
        for mode in sorted(MODES, key=lambda m: m == "ship"):     # ship last: cf-af2 is left the shipped build
            build(mode)
    cases = [(n, i) for n, i, _ in gate.fold_cases() if not ONLY or n in ONLY]
    by_model = {}
    for name, inputs in cases:
        model = next((f.split("=", 1)[1] for f in inputs if f.startswith("--model=")), "model_1_ptm")
        by_model.setdefault(model, []).append((name, inputs))
    orders = [(f"gate-{model}", model, cs + cs[:1]) for model, cs in by_model.items()]
    named = dict(cases)
    if all(n in named for n in ("6mrr-x12-monomer", "5caj-msa")):
        orders.append(("x12-msa-x12", "model_1_ptm", [(n, named[n]) for n in ("6mrr-x12-monomer", "5caj-msa",
                                                                            "6mrr-x12-monomer")]))
    control, failed = MODES[0], 0
    runs = MODES + ([control + "r"] if REPEAT else [])
    results = {}            # mode -> {key: pdb}
    for mode in runs:
        bmode = mode.rstrip("r")
        got = {}
        for name, inputs in cases:
            out, said = cold(bmode, mode, name, inputs)
            print(f"[{mode}] cold {name:24s} {said}", flush=True)
            if out:
                got["cold " + name] = out
            else:
                failed += 1
        for tag, model, order in orders:
            outs, err = served_run(bmode, mode, model, order, tag)
            if err:
                print(f"[{mode}] served {tag}: FAILED {err}", flush=True)
                failed += 1
                continue
            for key, out in outs:
                got[f"served {tag} {key}"] = out
            print(f"[{mode}] served {tag}: {len(outs)} folds", flush=True)
        results[mode] = got
    print(f"\nagainst the control (mode {control}), ATOM records byte for byte:")
    for mode in runs[1:]:
        for key, ref in results[control].items():
            out = results[mode].get(key)
            if not out:
                print(f"  [{mode}] {key:48s} MISSING"); failed += 1; continue
            a, b = atom_lines(ref), atom_lines(out)
            same = sum(x == y for x, y in zip(a, b))
            ok = a == b
            failed += not ok
            print(f"  [{mode}] {key:48s} " + ("identical" if ok else f"DIFFERS ({len(a) - same} of {len(a)} atoms)"),
                  flush=True)
    print(f"\n{failed} problem(s)" if failed else "\nall identical", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
