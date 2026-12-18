#!/usr/bin/env python3
"""Instruction mix of one kernel in an AMDGPU assembly listing (hipcc --save-temps, the *.lto.s or *-gfxNNN.s file).

    asm_stats.py LISTING.s KERNEL_SUBSTRING

Prints the kernel's register and LDS use, then instruction counts by class for the whole kernel and for its largest
loop (the basic blocks between a backward branch's target label and the branch). Static counts: each instruction once,
however often it runs.
"""

import collections
import re
import sys

CLASSES = [
    ("mfma", re.compile(r"^v_mfma")),
    ("ds_bpermute", re.compile(r"^ds_bpermute")),
    ("ds_read", re.compile(r"^ds_read")),
    ("ds_write", re.compile(r"^ds_write")),
    ("dpp", re.compile(r"dpp|row_ror|quad_perm")),
    ("global_load", re.compile(r"^(global|buffer)_load")),
    ("global_store", re.compile(r"^(global|buffer)_store")),
    ("v_exp", re.compile(r"^v_exp")),
    ("cvt", re.compile(r"^v_cvt")),
    ("v_cndmask", re.compile(r"^v_cndmask")),
    ("s_waitcnt", re.compile(r"^s_waitcnt")),
    ("s_barrier", re.compile(r"^s_barrier")),
    ("scratch", re.compile(r"^(scratch|buffer_store_dword .*off.*s\[0:3\])")),
    ("other_valu", re.compile(r"^v_")),
    ("other_salu", re.compile(r"^s_")),
]


def kernel_lines(lines, sub):
    """The body of the first function whose label contains sub."""
    start = next((i for i, l in enumerate(lines) if re.match(r"^_Z\S*:\s*(;.*)?$", l) and sub in l), None)
    if start is None:
        raise SystemExit(f"no kernel label containing {sub!r}")
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip().startswith(".Lfunc_end"))
    return lines[start:end], lines[start].split(":")[0]


def classify(body):
    counts = collections.Counter()
    for raw in body:
        ins = raw.split(";")[0].strip()
        if not ins or ins.endswith(":") or ins.startswith("."):
            continue
        cls = next((name for name, rx in CLASSES if rx.search(ins.split()[0] if name != "dpp" else ins)), "other")
        counts[cls] += 1
        counts["total"] += 1
    return counts


def largest_loop(body):
    labels = {l.split(":")[0]: i for i, l in enumerate(body) if re.match(r"^\.LBB\S+:", l)}
    best = (0, 0)
    for i, l in enumerate(body):
        m = re.match(r"^\s*s_(cbranch_\w+|branch)\s+(\.LBB\S+)", l)
        start = labels.get(m.group(2), i) if m else i
        if start < i and i - start > best[1] - best[0]:
            best = (start, i)
    return body[best[0] : best[1] + 1]


def metadata(lines, name):
    out = {}
    for i, l in enumerate(lines):
        if l.strip() == f".amdhsa_kernel {name}":
            for m in lines[i : i + 80]:
                for key in (
                    "next_free_vgpr",
                    "next_free_sgpr",
                    "accum_offset",
                    "group_segment_fixed_size",
                    "private_segment_fixed_size",
                ):
                    if m.strip().startswith(f".amdhsa_{key} "):
                        out[key] = m.split()[-1]
                if m.strip() == ".end_amdhsa_kernel":
                    return out
    return out


def show(title, counts):
    print(
        title
        + ": "
        + "  ".join(f"{k} {counts[k]}" for k in ["total"] + [n for n, _ in CLASSES] + ["other"] if counts[k])
    )


def main():
    path, sub = sys.argv[1], sys.argv[2]
    with open(path) as f:
        lines = f.read().splitlines()
    body, name = kernel_lines(lines, sub)
    print(name)
    print("  " + "  ".join(f"{k} {v}" for k, v in metadata(lines, name).items()))
    show("  kernel", classify(body))
    show("  largest loop", classify(largest_loop(body)))


if __name__ == "__main__":
    main()
