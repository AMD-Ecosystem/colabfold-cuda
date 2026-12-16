"""Designability of cf-rfd4p's designs, FP8 pair transition on against off: each arm generates N designs a length (one
process, --designs=N, the same seeds), every design's own sequence is refolded by a resident cf-ef2 (ESMFold2-Fast on
ESM-C 6B, 200 scheduled steps), and the design is scored against its refold - CA RMSD after superposition (scRMSD),
designable at < 2 A - with the refold's pLDDT.

    python3 dev/tools/rfd4p/designability.py <out dir> <L:N,L:N,...> [seed] [--arm-flag=<flag>] [--weights=<dir>]
                                         [--ef2-trunk=<dir>] [--ef2-tower=<dir>]

The arms: --arm-flag= names the flag the "off" arm adds (default --no-fp8, every FP8 form off: the pair transition and
whatever else the card takes in FP8). Bundles, each a flag: --weights= (~/.cache/localfold/af3am-rfd4p),
--ef2-trunk= (~/.cache/localfold/af3am-esmfold2_fast), --ef2-tower= (~/.cache/localfold/af3am-esmc) - af3-any-model's
blobs, which `cpp/featurise/fetch-weights ef2-fast` fetches. Needs numpy, and cf-rfd4p and cf-ef2 built (bash build.sh rfd4p ef2).
Written on the DGX Spark (2026-11-13); see dev/rfd4p-fp8-handoff.md.
"""
import argparse, glob, os, re, subprocess, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CACHE = os.path.expanduser("~/.cache/localfold")
parser = argparse.ArgumentParser(description="cf-rfd4p's designability, one switch on against off",
                                 allow_abbrev=False)
parser.add_argument("out", help="the output directory")
parser.add_argument("spec", help="L:N,L:N,... - N designs at each length L")
parser.add_argument("seed", nargs="?", help="the designs' seed (cf-rfd4p --seed=)")
parser.add_argument("--arm-flag", default="--no-fp8", help="the flag the off arm adds (default --no-fp8)")
parser.add_argument("--weights", default=os.path.join(CACHE, "af3am-rfd4p"), help="af3-any-model's rfd4p weights")
parser.add_argument("--ef2-trunk", default=os.path.join(CACHE, "af3am-esmfold2_fast"), help="the refolder's trunk blob")
parser.add_argument("--ef2-tower", default=os.path.join(CACHE, "af3am-esmc"), help="the refolder's ESM-C blob")
ARGS = parser.parse_args()
OUT = ARGS.out
SPEC = [tuple(int(v) for v in x.split(":")) for x in ARGS.spec.split(",")]
SEED = [f"--seed={ARGS.seed}"] if ARGS.seed is not None else []
THREE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
             MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
TRUNK, TOWER, INT8 = ARGS.ef2_trunk, ARGS.ef2_tower, ARGS.weights


def cas(path):
    seq, xyz, bf = [], [], []
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            seq.append(THREE.get(l[17:20], "X")); xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            bf.append(float(l[60:66]))
    return "".join(seq), np.array(xyz), np.array(bf)


def rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max(0.0, ((a * a).sum() + (b * b).sum() - 2 * s.sum()) / len(a))))


os.makedirs(OUT, exist_ok=True)
designs = []      # (arm, L, path)
ARMFLAG = ARGS.arm_flag     # (the flag the off arm adds)
for arm, extra in (("off", [ARMFLAG]), ("on", [])):
    for L, N in SPEC:
        job = os.path.join(OUT, f"job-{L}.json")
        open(job, "w").write('{"contig":"a1:%d-%dP","nsteps":60,"recycleSchedule":"medium"}' % (L, L))
        base = os.path.join(OUT, f"{arm}-{L}.pdb")
        t = time.time()
        p = subprocess.run([os.path.join(REPO, "cf-rfd4p"), f"--job={job}", "--weights=" + INT8,
                            f"--out={base}", "--fast", f"--designs={N}"] + SEED + extra, cwd=REPO, capture_output=True, text=True)
        if p.returncode: sys.exit(p.stdout[-800:] + p.stderr[-800:])
        files = [base] + [base[:-4] + f"_{k}.pdb" for k in range(2, N + 1)]
        print(f"{arm} L={L}: {N} designs in {time.time() - t:.0f} s", flush=True)
        designs += [(arm, L, f) for f in files]

# refold every design's sequence on one resident cf-ef2
root = os.path.join(OUT, "ef2"); subprocess.run(["rm", "-rf", root]); jobs = os.path.join(root, "jobs"); os.makedirs(jobs)
for i, (_, _, f) in enumerate(designs):
    seq = cas(f)[0]
    p = subprocess.run([os.path.join(REPO, "cpp", "featurise", "ef2-featurise"), f"{root}/d{i}", f"--weights={TRUNK}",
                        f"--sequence={seq}"], cwd=REPO, capture_output=True, text=True)
    if p.returncode: sys.exit(p.stderr[-500:])
log = open(os.path.join(root, "server.log"), "w")
proc = subprocess.Popen([os.path.join(REPO, "cf-ef2"), "-", f"--weights={TRUNK}", f"--esmc-weights={TOWER}", "--fast",
                         "--warm=96,800", "--passes=21", f"--serve={jobs}"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
while "serving" not in open(log.name).read():
    if proc.poll() is not None: sys.exit(open(log.name).read()[-800:])
    time.sleep(0.1)
rows = []
for i, (arm, L, f) in enumerate(designs):
    job = os.path.join(jobs, f"{i:04d}"); out = f"{root}/r{i}.pdb"
    with open(job + ".tmp", "w") as fh: fh.write(f"{root}/d{i}\n--out={out}\n--steps=200\n")
    os.rename(job + ".tmp", job + ".job")
    while not os.path.exists(job + ".done"):
        if proc.poll() is not None: sys.exit("ef2 server died: " + open(log.name).read()[-800:])
        time.sleep(0.02)
    _, d, _ = cas(f); _, r, b = cas(out)
    rows.append((arm, L, rmsd(d, r), float(b.mean())))
with open(os.path.join(jobs, "~quit.tmp"), "w") as fh: fh.write("quit\n")
os.rename(os.path.join(jobs, "~quit.tmp"), os.path.join(jobs, "~quit.job")); proc.wait(60)

for L, _ in SPEC:
    for arm in ("off", "on"):
        r = [x for x in rows if x[0] == arm and x[1] == L]
        sc = np.array([x[2] for x in r]); pl = np.array([x[3] for x in r])
        print(f"L={L} {ARMFLAG} {arm:3s}  n={len(r):2d}  scRMSD median {np.median(sc):5.2f} mean {sc.mean():5.2f}  designable(<2A) "
              f"{(sc < 2).sum():2d}/{len(r)}  pLDDT mean {pl.mean():5.1f}   each: " + " ".join(f"{v:.1f}" for v in sc))
print("DESIGNABILITY-DONE")
