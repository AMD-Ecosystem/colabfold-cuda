#!/usr/bin/env python3
"""OpenFold3's Triton triangle attention kernel against cf-af3's flashGrid2R, on the same inputs and fp64 oracle.

    python3 of3_compare.py --lib build/libtriattn.so --n 1208 [--rows R] [--scales typical|wide] [--inputs DUMP]

Needs torch with ROCm and an installed openfold3 (its ``core/kernels/triton/evoformer.py``). The inputs are the
harness's f16 ones (``bench`` makes the same for a seed). OpenFold3 runs its kernel the way its
``Attention(use_triton_triangle_kernels=True)`` does at inference: q, k, v as [1, rows, n, H, D], the additive
key-mask bias [1, rows, 1, 1, n] (zeros: every token real), the pair bias in natural-log units as OpenFold3 lays it
out (a [n, n, H] projection permuted to [1, 1, H, n, n]), the default scale 1/sqrt(D), and the gate applied after,
``o * sigmoid(g)``. It is run with each requested operand dtype: fp16 (the same values cf-af3 reads), bf16, and fp32
under torch's "ieee" and "tf32" fp32 matmul settings (OpenFold3's inference default, fp32_matmul_precision "high",
is the latter).

Correctness: every implementation against the fp64 reference of the inputs it was given, on the checked rows (the
gate applied in fp64 to OpenFold3's kernel output, so the number is the kernel's error); for fp16 and fp32 that is
``bench``'s own reference kernel. Timing: per-call torch.cuda.Event, warm-up, interleaved repeats, median.
"""

import argparse
import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from openfold3.core.kernels.triton import dot_precision
from openfold3.core.kernels.triton.evoformer import TritonEvoformer

D = 32
QUERY_PAD = 128
PEAK_F16_TFLOPS = 2500.0
SCALES = {"typical": (1.0, 1.0, 1.0, 2.0, 2.0), "wide": (3.0, 3.0, 1.0, 3.0, 8.0)}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32, "fp32-tf32": torch.float32}


@dataclass
class Problem:
    n: int
    rows: int
    heads: int
    stride: int
    qkvg: torch.Tensor  # f16, flat, (rows * n + QUERY_PAD) * 4W
    bias: torch.Tensor  # f16, flat, heads * n * stride, log2 units

    @property
    def width(self) -> int:
        return self.heads * D

    def roles(self) -> torch.Tensor:
        """[rows, n, 4, heads, D] view of q, k, v and the gate."""
        return self.qkvg[: self.rows * self.n * 4 * self.width].view(self.rows, self.n, 4, self.heads, D)

    def bias_natural(self) -> torch.Tensor:
        """[heads, n, n] fp64, natural-log units."""
        return self.bias.view(self.heads, self.n, self.stride)[:, :, : self.n].double() * math.log(2.0)


@dataclass
class Err:
    rel_rms: float
    max_abs_over_max_ref: float
    cosine: float
    non_finite: int

    def __str__(self) -> str:
        return (
            f"relRMS {self.rel_rms:.3e}  maxAbs/max|ref| {self.max_abs_over_max_ref:.3e}  cosine {self.cosine:.9f}"
            f"  non-finite {self.non_finite}"
        )


def check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what}: HIP error {rc}")


def stream_ptr() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def ptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def default_rows(n: int) -> int:
    """cf-af3's rows a launch with memory to spare (pairtrack.cuh)."""
    return min(n, max(256, (1 << 19) // n))


def read_dump(directory: Path) -> tuple[int, int, int, int, torch.Tensor, torch.Tensor]:
    n, rows, heads, stride = map(int, (directory / "meta.txt").read_text().split())
    qkvg = torch.from_numpy(np.fromfile(directory / "qkvg.f16", dtype="float16"))
    bias = torch.from_numpy(np.fromfile(directory / "bias.f16", dtype="float16"))
    if qkvg.numel() != rows * n * 4 * heads * D or bias.numel() != heads * n * stride:
        raise ValueError(f"{directory}: sizes do not match meta.txt")
    return n, rows, heads, stride, qkvg, bias


def make_problem(lib: ctypes.CDLL, args: argparse.Namespace) -> Problem:
    if args.inputs:
        n, dump_rows, heads, stride, qkvg_h, bias_h = read_dump(Path(args.inputs))
        rows = args.rows or dump_rows
        if rows > dump_rows:
            raise ValueError(f"the dump has {dump_rows} rows, {rows} asked")
    else:
        n, heads = args.n, 4
        rows, stride = args.rows or default_rows(n), (n + 7) // 8 * 8
    width = heads * D
    qkvg = torch.zeros((rows * n + QUERY_PAD) * 4 * width, dtype=torch.float16, device="cuda")
    bias = torch.empty(heads * n * stride, dtype=torch.float16, device="cuda")
    if args.inputs:
        qkvg[: rows * n * 4 * width] = qkvg_h[: rows * n * 4 * width].cuda()
        bias.copy_(bias_h.cuda())
    else:
        sq, sk, sv, sg, sb = SCALES[args.scales]
        check(
            lib.triFill(
                ptr(qkvg),
                ctypes.c_size_t(rows * n * 4 * width),
                ptr(bias),
                ctypes.c_size_t(bias.numel()),
                n,
                heads,
                stride,
                ctypes.c_float(sq),
                ctypes.c_float(sk),
                ctypes.c_float(sv),
                ctypes.c_float(sg),
                ctypes.c_float(sb),
                ctypes.c_ulonglong(args.seed),
                stream_ptr(),
            ),
            "triFill",
        )
    torch.cuda.synchronize()
    return Problem(n, rows, heads, stride, qkvg, bias)


def checked_rows(rows: int, k: int) -> list[int]:
    r = {0, rows - 1} | {rows * i // (k - 1) for i in range(1, k - 1)} | ({1} if rows > 1 else set())
    return sorted(r)


def lib_reference(lib: ctypes.CDLL, p: Problem, rows: list[int]) -> torch.Tensor:
    """bench's fp64 reference kernel on the f16 inputs: [len(rows), n, W]."""
    idx = torch.tensor(rows, dtype=torch.int32, device="cuda")
    ref = torch.empty(len(rows), p.n, p.width, dtype=torch.float64, device="cuda")
    check(
        lib.triReference(
            ptr(p.qkvg),
            ptr(p.bias),
            p.stride,
            p.n,
            p.heads,
            ctypes.c_double(D**-0.5),
            ptr(idx),
            len(rows),
            ptr(ref),
            stream_ptr(),
        ),
        "triReference",
    )
    torch.cuda.synchronize()
    return ref


def torch_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, bias: torch.Tensor, rows: list[int]
) -> torch.Tensor:
    """fp64 reference of the given operands ([rows, n, H, D] each; bias [H, n, n] natural) at the checked rows."""
    out = []
    for r in rows:
        qd, kd, vd, gd = (t[r].double() for t in (q, k, v, g))
        heads = []
        for h in range(qd.shape[1]):
            s = (qd[:, h] @ kd[:, h].T) * D**-0.5 + bias[h]
            heads.append(torch.softmax(s, dim=-1) @ vd[:, h] * torch.sigmoid(gd[:, h]))
        out.append(torch.stack(heads, dim=1).reshape(qd.shape[0], -1))
    return torch.stack(out)


def errors(got: torch.Tensor, ref: torch.Tensor) -> Err:
    got = got.double()
    finite = torch.isfinite(got)
    d = torch.where(finite, got - ref, torch.zeros_like(ref))
    cosine = torch.nn.functional.cosine_similarity(torch.where(finite, got, 0).flatten(), ref.flatten(), dim=0)
    return Err(
        (d.norm() / ref.norm()).item(),
        (d.abs().max() / ref.abs().max()).item(),
        cosine.item(),
        int((~finite).sum().item()),
    )


@dataclass
class Of3Inputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    mask: torch.Tensor
    pair_bias: torch.Tensor


def of3_inputs(p: Problem, dtype: torch.dtype) -> Of3Inputs:
    x = p.roles()
    q, k, v, g = (x[:, :, i].to(dtype).contiguous().unsqueeze(0) for i in range(4))
    # OpenFold3's pair bias: linear_z(x) is [n, n, H], permuted to [H, n, n] (a strided view)
    bias_nhw = p.bias_natural().to(dtype).permute(1, 2, 0).contiguous()
    pair_bias = bias_nhw.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
    mask = torch.zeros(1, p.rows, 1, 1, p.n, dtype=dtype, device="cuda")
    return Of3Inputs(q, k, v, g, mask, pair_bias)


def run_of3(x: Of3Inputs) -> torch.Tensor:
    return TritonEvoformer(x.q, x.k, x.v, x.mask, x.pair_bias, True)


def set_fp32_precision(name: str) -> None:
    torch.backends.cuda.matmul.fp32_precision = "tf32" if name == "fp32-tf32" else "ieee"


def time_calls(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    events[0].record()
    for i in range(iters):
        fn()
        events[i + 1].record()
    torch.cuda.synchronize()
    return [events[i].elapsed_time(events[i + 1]) for i in range(iters)]


def median(xs: list[float]) -> float:
    return sorted(xs)[len(xs) // 2]


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def correctness(lib: ctypes.CDLL, p: Problem, names: list[str], rows: list[int]) -> None:
    ref16 = lib_reference(lib, p, rows)
    x = p.roles()
    torch_ref16 = torch_reference(x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3], p.bias_natural(), rows)
    print(
        f"oracle: torch fp64 against bench's fp64 kernel on the f16 inputs: max abs diff "
        f"{(torch_ref16 - ref16).abs().max().item():.3e} (max |ref| {ref16.abs().max().item():.3e})"
    )
    print(f"  {'f16 storage floor':<34} {errors(ref16.half(), ref16)}")
    out = torch.empty(p.rows * p.n * p.width, dtype=torch.float16, device="cuda")
    check(
        lib.triBaseline(
            ptr(p.qkvg),
            ptr(p.bias),
            p.stride,
            ptr(out),
            p.n,
            p.heads,
            ctypes.c_size_t(p.rows),
            ctypes.c_float(D**-0.5),
            stream_ptr(),
        ),
        "triBaseline",
    )
    torch.cuda.synchronize()
    print(f"  {'cf-af3 flashGrid2R (f16)':<34} {errors(out.view(p.rows, p.n, p.width)[rows], ref16)}")
    for name in names:
        dtype = DTYPES[name]
        set_fp32_precision(name)
        x3 = of3_inputs(p, dtype)
        with torch.no_grad():
            o = run_of3(x3)[0].double()  # [rows, n, H, D]
        gated = (o[rows] * torch.sigmoid(x3.gate[0][rows].double())).reshape(len(rows), p.n, -1)
        # against the oracle cf-af3 is held to (its f16 inputs; the natural-log bias rounded to this dtype differs
        # from them), and against the fp64 result of the operands this kernel was actually given
        own = torch_reference(x3.q[0], x3.k[0], x3.v[0], x3.gate[0], x3.pair_bias[0, 0].double(), rows)
        mode = dot_precision.current_dot_precision(fp32_operands=dtype == torch.float32)
        print(
            f"  {'OF3 Triton ' + name + ' vs f16-input fp64':<34} {errors(gated, ref16)}   (tl.dot input_precision {mode})"
        )
        print(f"  {'OF3 Triton ' + name + ' vs own-input fp64':<34} {errors(gated, own)}")


def timing(lib: ctypes.CDLL, p: Problem, names: list[str], args: argparse.Namespace) -> None:
    out = torch.empty(p.rows * p.n * p.width, dtype=torch.float16, device="cuda")

    def cf():
        check(
            lib.triBaseline(
                ptr(p.qkvg),
                ptr(p.bias),
                p.stride,
                ptr(out),
                p.n,
                p.heads,
                ctypes.c_size_t(p.rows),
                ctypes.c_float(D**-0.5),
                stream_ptr(),
            ),
            "triBaseline",
        )

    impls = {"cf-af3": (cf, None)}
    for name in names:
        x3 = of3_inputs(p, DTYPES[name])
        impls[f"of3-{name}"] = (lambda x3=x3: run_of3(x3), name)
        o = run_of3(x3)
        impls[f"of3-{name}-gate-only"] = (lambda x3=x3, o=o: o * torch.sigmoid(x3.gate), name)
    times: dict[str, list[float]] = {k: [] for k in impls}
    keys = list(impls)
    with torch.no_grad():
        for r in range(args.repeats):
            for key in keys[r % len(keys) :] + keys[: r % len(keys)]:
                fn, name = impls[key]
                if name:
                    set_fp32_precision(name)
                times[key] += time_calls(fn, args.warmup, args.iters)
    flop = 4.0 * D * p.heads * p.rows * p.n * p.n
    base = median(times["cf-af3"])
    for key, t in times.items():
        m = median(t)
        tf = (
            ""
            if key.endswith("-gate-only")
            else f"  {flop / (m * 1e-3) / 1e12:6.1f} TFLOP/s = {100 * flop / (m * 1e-3) / 1e12 / PEAK_F16_TFLOPS:.2f}% of {PEAK_F16_TFLOPS:.0f}"
        )
        print(
            f"TIME {key:<20} n {p.n} rows {p.rows}: median {m:9.3f} ms (p10 {pct(t, 0.1):.3f}, p90 {pct(t, 0.9):.3f}; "
            f"{len(t)} calls)  {100 * m / base:6.1f}% of cf-af3{tf}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--n", type=int, default=1208)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--scales", choices=sorted(SCALES), default="typical")
    ap.add_argument("--inputs", type=str, default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtypes", default="fp16,bf16,fp32,fp32-tf32")
    ap.add_argument("--check-rows", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-time", action="store_true")
    args = ap.parse_args()
    names = args.dtypes.split(",")
    for name in names:
        if name not in DTYPES:
            raise ValueError(f"unknown dtype {name}; expected some of {sorted(DTYPES)}")
    torch.zeros(1, device="cuda")  # torch's HIP runtime first, so the library binds to it
    lib = ctypes.CDLL(str(args.lib))
    hip = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libamdhip64" in line}
    if len(hip) != 1:
        raise RuntimeError(f"expected one HIP runtime in the process, found {sorted(hip)}")
    print(f"HIP runtime: {hip.pop()}")
    p = make_problem(lib, args)
    print(
        f"torch {torch.__version__} hip {torch.version.hip} device {torch.cuda.get_device_name()}  n {p.n} rows {p.rows} "
        f"heads {p.heads}  inputs {args.inputs or args.scales + ' random'}  OF3_TRITON_EXP2={os.environ.get('OF3_TRITON_EXP2')}"
    )
    correctness(lib, p, names, checked_rows(p.rows, args.check_rows))
    if not args.no_time:
        timing(lib, p, names, args)


if __name__ == "__main__":
    main()
