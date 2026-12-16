#!/usr/bin/env bash
# The same folds on any GPU, to hold one machine's native ports against another's:
#
#   dev/tools/crosscheck.sh <out dir>
#
# Each input is featurised here by the native featurisers (cpp/featurise, deterministic and byte for byte the
# page's), each port built for this GPU (build.sh), and every fold's log line and PDB kept in <out>: compare two machines' <out> dirs with
# af3/score.py (CA RMSD between the two PDBs of a case) and the pLDDT/pTM lines. Every port reads af3-any-model's
# files as fetch-weights places them (fetched the first time).
set -uo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; N="$repo"; F="$N/cpp/featurise"
bash "$N/build.sh" featurise || exit 1
out="$1"; shift; mkdir -p "$out"
arch="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader > "$out/gpu.txt"
log="$out/log.txt"; : > "$log"
run() {      # (shell timing: a Colab image has no /usr/bin/time)
  local name="$1" t0 rc; shift; t0=$(date +%s.%N)
  { echo "== $name"; "$@" 2>&1; rc=$?; echo "wall $(awk "BEGIN{printf \"%.2f\", $(date +%s.%N) - $t0}") s"; echo "exit $rc"; } >> "$log" 2>&1
}
build() { bash "$N/build.sh" "$1" >> "$log" 2>&1; }      # (cf-<port>, the featuriser linked in)
S6=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE
seqof() { python3 - "$1" "$2" <<'EOF'
import sys
three = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K",
             MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V", MSE="M")
seen, s = set(), ""
for l in open(sys.argv[1]):
    if l.startswith(("ATOM", "HETATM")) and l[12:16] == " CA " and l[21] == sys.argv[2] and l[22:27] not in seen:
        seen.add(l[22:27]); s += three.get(l[17:20], "X")
print(s)
EOF
}
wdir() { "$F/fetch-weights" "$1" | sed -n "s|^$1: \(/.*\)|\1|p"; }    # (a model's directories, one a line)
FX="$repo/fixtures"; S5=$(seqof "$FX/5caj-crystal.pdb" A); SA=$(seqof "$FX/1brs-crystal.pdb" A); SD=$(seqof "$FX/1brs-crystal.pdb" D)
in="$out/inputs"; mkdir -p "$in"

mapfile -t ED < <(wdir ef2-fast-600m)
EF=(--weights="${ED[0]}" --esmc-weights="${ED[1]}")
if [ ${#ED[@]} -eq 2 ]; then
  build ef2
  ex() { local d="$in/ef2-$1"; shift; [ -f "$d/model.idx" ] || "$F/ef2-featurise" "$d" "$@" > /dev/null; }
  ex 6mrr --sequence=$S6; ex 5caj --sequence=$S5; ex 1brs --sequence=$SA:$SD
  ex gol-sep --sequence=$S6 --ligands=GOL --modify=SEP@3; ex dna --sequence=GCGATCGATCGC:GCGATCGATCGC --kinds=dna,dna
  for c in 6mrr 5caj 1brs gol-sep dna; do run ef2-$c "$N/cf-ef2" "$in/ef2-$c" "${EF[@]}" --fast --warm=96,800 --out="$out/ef2-$c.pdb"; done
  run ef2-6mrr-f32 "$N/cf-ef2" "$in/ef2-6mrr" "${EF[@]}" --out="$out/ef2-6mrr-f32.pdb"
fi
AD=$(wdir af3)                                       # (DeepMind's terms: fetched only once accepted)
AW=(--weights="$AD" --family=af3)
if [ -n "$AD" ]; then
  build af3
  ex3() { local d="$in/af3-$1"; shift; [ -f "$d/model.idx" ] || "$F/af3-featurise" "$d" --no-weights --family=af3 "$@" > /dev/null; }
  ex3 6mrr --sequence=$S6; ex3 5caj-tmpl --sequence=$S5 --template="$FX/5caj-crystal.pdb:A"
  ex3 1brs-tmpl --sequence=$SA:$SD --template="$FX/1brs-crystal.pdb:A@0+$FX/1brs-crystal.pdb:D@1"; ex3 gol --sequence=$S6 --ligands=GOL
  for c in 6mrr 5caj-tmpl 1brs-tmpl gol; do run af3-$c "$N/cf-af3" "$in/af3-$c" "${AW[@]}" --fold --fast --out="$out/af3-$c.pdb"; done
  run af3-6mrr-f32 "$N/cf-af3" "$in/af3-6mrr" "${AW[@]}" --fold --steps=20 --out="$out/af3-6mrr-f32.pdb"
fi
D1=$(wdir model_1_ptm); DM=$(wdir model_1_multimer_v3)
M1=(--weights="$D1")
MM=(--weights="$DM")
if [ -n "$D1" ]; then
  build af2
  ex2() { local d="$in/af2-$1" b="$2"; shift 2; [ -f "$d/model.idx" ] || "$F/af2-featurise" "$d" --weights="$b" "$@" > /dev/null; }
  ex2 6mrr "$D1" --sequence=$S6; ex2 5caj-tmpl "$D1" --sequence=$S5 --template="$FX/5caj-crystal.pdb:A"
  run af2-6mrr "$N/cf-af2" "$in/af2-6mrr" "${M1[@]}" --fast --out="$out/af2-6mrr.pdb"
  run af2-5caj-tmpl "$N/cf-af2" "$in/af2-5caj-tmpl" "${M1[@]}" --fast --recycles=0 --out="$out/af2-5caj-tmpl.pdb"
  run af2-6mrr-f32 "$N/cf-af2" "$in/af2-6mrr" "${M1[@]}" --out="$out/af2-6mrr-f32.pdb"
  if [ -n "$DM" ]; then
    ex2 1brs-tmpl "$DM" --sequence=$SA:$SD --template="$FX/1brs-crystal.pdb:A+D"
    run af2-1brs-tmpl "$N/cf-af2" "$in/af2-1brs-tmpl" "${MM[@]}" --fast --out="$out/af2-1brs-tmpl.pdb"
  fi
fi
echo done > "$out/DONE"
