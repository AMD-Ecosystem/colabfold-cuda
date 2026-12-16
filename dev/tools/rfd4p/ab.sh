#!/usr/bin/env bash
# Timing of one FP8 switch, on against off, interleaved (on off on off) at each length: an unconditioned monomer,
# 60 steps, the default path, two designs a run (the second is the warm one; the last "sampling" line is reported).
#   bash dev/tools/rfd4p/ab.sh [--weights=<bundle>] [the off arm's flag, default --no-fp8] [lengths, default "128 256 512"]
# --weights=<bundle> names the bundle (default ~/.cache/localfold/af3am-rfd4p). See dev/rfd4p-fp8-handoff.md.
set -u
here="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$here"
int8="$HOME/.cache/localfold/af3am-rfd4p"; words=()
for a in "$@"; do
  case "$a" in
    --weights=?*) int8="${a#--weights=}" ;;
    --weights|--weights=) echo "--weights= names a weights directory" >&2; exit 1 ;;
    *) words+=("$a") ;;
  esac
done
sw="${words[0]:---no-fp8}"; lens="${words[1]:-128 256 512}"; tmp="$(mktemp -d)"
for L in $lens; do
  echo "{\"contig\":\"a1:$L-${L}P\",\"nsteps\":60,\"recycleSchedule\":\"medium\"}" > "$tmp/job-$L.json"
  for arm in on off on off; do
    off=(); [ $arm = off ] && off=("$sw")
    ./cf-rfd4p --job="$tmp/job-$L.json" --weights="$int8" --out="$tmp/ab-$L-$arm.pdb" --designs=2 ${off[@]+"${off[@]}"} > "$tmp/ab.log" 2>&1
    echo "L=$L $sw $arm rc=$? $(grep -oE "sampling [0-9.]+ s" "$tmp/ab.log" | tail -1)"
  done
done
rm -rf "$tmp"
