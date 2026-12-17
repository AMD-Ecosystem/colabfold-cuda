"""Which gate baseline a Metal gate holds this Mac to: one file a chip, metal/<port>/gate-baseline.<chip>.json.

A different GPU rounds differently, and a case can settle somewhere else on one chip while its neighbours do not - so
each chip keeps its own numbers. One shared file held both and could not be right for both: the M5 re-recorded AF3's
kitchen sink at its own pLDDT 74.50 (3f4ab2c0) where the M2 folds the same code at 75.37, and the M2's gate failed.
A chip with no file of its own yet is held to its generation's (an M5 Pro to the M5's: the same GPU family runs the same
kernels in the same order - only the fit check reads the memory size), else to the M2's, and says so; `--write` records
its own.
"""
import os
import re
import subprocess


def chip():
    """'m2', 'm5', 'm4-pro' - the Apple chip, from the CPU's brand string."""
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
    except OSError:
        brand = ""
    slug = re.sub(r"[^a-z0-9]+", "-", brand.strip().lower().replace("apple", "")).strip("-")
    return slug or "unknown"


def baseline(here, write=False):
    """This chip's baseline file in `here` - to write, always its own; to read, its own, else its generation's ('m5-pro'
    -> 'm5'), else the M2's."""
    own = os.path.join(here, f"gate-baseline.{chip()}.json")
    if write or os.path.exists(own):
        return own
    generation = re.match(r"m\d+", chip())
    if generation and generation.group(0) != chip():
        family = os.path.join(here, f"gate-baseline.{generation.group(0)}.json")
        if os.path.exists(family):
            print(f"(no gate baseline for this chip ({chip()}): held to the {generation.group(0).upper()}'s - --write "
                  "records its own)")
            return family
    print(f"(no gate baseline for this chip ({chip()}): held to the M2's - --write records its own)")
    return os.path.join(here, "gate-baseline.m2.json")


def amd_gpu():
    """'AMD Instinct MI300X', 'AMD Radeon RX 7900 XTX' - the first AMD GPU's name from rocminfo, else its gfx target."""
    try:
        text = subprocess.run(["rocminfo"], capture_output=True, text=True).stdout
    except OSError:
        return ""
    for agent in text.split("*******")[1:]:
        gfx = re.search(r"^\s*Name:\s*(gfx[0-9a-f]+)\s*$", agent, re.M)
        if gfx:
            name = re.search(r"^\s*Marketing Name:\s*(.*?)\s*$", agent, re.M)
            return (name.group(1) if name else "") or gfx.group(1)
    return ""


def gpu():
    """'a100-sxm4-40gb', 'gh200-480gb', 'rtx-pro-6000-...' - the first CUDA device's name, from nvidia-smi; on a ROCm
    machine the first AMD GPU's ('mi300x', 'mi355x', 'radeon-rx-7900-xtx')."""
    try:
        name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                              capture_output=True, text=True).stdout
    except OSError:
        name = ""
    if not name.strip():
        name = re.sub(r"\b(amd|instinct)\b", "", amd_gpu().lower())
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower().replace("nvidia", "")).strip("-")
    return slug or "unknown"


def cuda_baseline(here, write=False):
    """The CUDA gates' rule, the Macs' one: an A100 reads and writes gate-baseline.json (the file every baseline here was
    recorded in); any other card its own gate-baseline.<gpu>.json, else the A100's, and says so. A chaotic fold settles
    somewhere else on another card's arithmetic - AF3's kitchen sink, pLDDT 69.52 on the A100 and 68.20 on a GH200 from
    byte-identical input - so a card held to another's numbers fails for being a different card."""
    shared = os.path.join(here, "gate-baseline.json")
    if gpu().startswith("a100"):
        return shared
    own = os.path.join(here, f"gate-baseline.{gpu()}.json")
    if write or os.path.exists(own):
        return own
    print(f"(no gate baseline for this GPU ({gpu()}): held to the A100's - --write records its own)")
    return shared
