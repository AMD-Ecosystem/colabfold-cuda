# Pair transition harness (MI355X)

A standalone harness for cf-af3's pair transition kernel on AMD Instinct MI355X (gfx950), so that faster versions
can be written against one fixed definition of correctness and timing. The baseline is the kernel cf-af3 runs
today, called as `af3/src/pairtrack.cuh` calls it. Before the matrix-core triangle attention it was 6.9% of cf-af3's
kernel time at 4967 tokens and 14.9% at 1208.

## The computation

AF3's pair transition (SwiGLU, factor 4), applied to every row of the pair (`rows = n * n` for `n` tokens), in place:

```text
xn  = LayerNorm(x) * scale + offset            (over the C = 128 channels, eps 1e-5, biased variance)
a   = xn W1[:, 0:I],  b = xn W1[:, I:2I]       (I = 512)
x  += (silu(a) * b) W2
```

## Layouts

| tensor | shape | type |
|---|---|---|
| `x` | `[rows][C]` | bf16 in the trunk (cf-af3's `PAIR16`), f32 in the confidence head's pairformer |
| `lnScale`, `lnOffset` | `[C]` | f32 |
| `W1` | `[C][2I]` | f16; columns `0..I-1` the SiLU'd half, `I..2I-1` the linear half |
| `W2` | `[I][C]` | f16 |

## The candidate interface

`transition.h`: implement

```cpp
void transitionCandidate(const TransitionArgs& args);   // asynchronous, on args.stream
const char* transitionCandidateName();
```

in one source file and build with `CANDIDATE=path/to/it.cu bash build.sh`. The file is compiled with the same flags
as cf-af3 (including `-include hip/cuda_to_hip.h`), so it may include `af3/src` headers. A candidate updates `x` in
place, must give the same output on every call, and must handle any row count. It may cache data derived from the
weights keyed by their addresses, as cf-af3 does; the harness never frees a weight buffer, so no address is reused.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=dev/spike/transition/candidate_a.cu bash dev/spike/transition/build.sh
./bench --n=1208 --impl=candidate                     # rows = n * n, bf16 pair, typical random inputs
./bench --n=4967 --impl=candidate
./bench --n=1208 --impl=candidate --pair=f32 --no-time
./bench --n=1208 --impl=candidate --scales=wide --no-time
./bench --inputs=DUMP_DIR --impl=candidate --no-time   # real activations, see below
./bench --sweep --impl=candidate                       # awkward row counts and the known-answer cases
```

Options: `--rows=R` (instead of `n * n`), `--pair=bf16|f32` (with `--inputs`, `f32` stores a bf16 dump's values
exactly as an f32 pair), `--scales=typical|wide`, `--case=random|constant|zerow2`, `--seed=S`, `--check-rows=K` (rows
compared against fp64, default 2048: the first two, the last two and others spread over the rest, or every row if
there are no more than K), `--warmup=3 --iters=10 --repeats=3`, `--no-time`, `--no-baseline` (with `--no-time`: the
implementation stands in for the baseline, for GPUs where cf-af3's fused kernel refuses the size; it needs more than
64 KiB of LDS below 6785 rows, so it does on an MI300X or MI200).

Run it on one MI355X with nothing else on that GPU. At 4967 tokens `x` is 6.3 GB in bf16 and the harness holds four
copies; the fp64 reference runs on the CPU for the checked rows (about a second).

## Correctness

Before anything is timed, `bench` runs the baseline and the chosen implementation once each, the implementation a
second time, and:

- computes the fp64 transition of the checked rows from the stored inputs (`reference.cuh`), and compares the update
  `y = out - x` of each implementation against it (relative RMS error, max abs error over max |y|, cosine), and the
  output itself;
- compares the implementation's whole output against the baseline's, as updates (on the GPU, every row);
- requires the second run to be bitwise identical to the first.

The bar (constants at the top of `bench.cu`), on the update of the checked rows against fp64:

- relative RMS error at most `1e-2` and at most 1.5 times the baseline's on the same inputs, but never asked to be
  below 3 times the storage floor (the error of storing the exact output);
- no element off by more than `5e-2` of max |y| and one unit in the last place of the stored output;
- no non-finite value anywhere, and the whole output's update within relative RMS `2e-2` of the baseline's (or twice
  the floor rule's).

On a bf16 pair the storage floor is most of the update's error: the update is small next to `x`, and rounding
`x + y` to bf16 loses its low bits. On the real activations below the floor and the baseline's error agree to four
digits (relative RMS 1.9e-2 to 2.8e-2), and the largest errors are one bf16 unit of a large `x`. Those runs check
the kernel's plumbing but say little about its arithmetic; the same dumps stored as f32 (`--pair=f32`) do, with a
floor near 4e-7 and the baseline at 0.9e-4 to 1.2e-4.

Known-answer cases (`--case=`): `zerow2` sets W2 to zero, so the output must equal the input bit for bit (it checks
the residual path and that no row outside the input is written or lost); `constant` makes every channel of a row
equal, a zero variance, so the LayerNorm's output is its offset (it checks the epsilon path).

`--sweep` runs the check (no timing) over rows in {1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 129, 255, 256, 257,
511, 513, 1000, 3392, 3393, 4097, 65537, 300001} (not multiples of any tile; 3393 rows is where the baseline's
dispatcher changes form), the four input cases (typical and wide random, constant, zerow2), and both pair types.

### Real activations

`af3/src/fusedtransition.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_TRANSITION=DIR` and it
logs every fused transition call to stderr and writes the inputs of calls `CF_DUMP_TRANSITION_AT` and the next
(counted from 0), the first `CF_DUMP_TRANSITION_ROWS` rows (default 2^18) and the weights, then exits.
`bench --inputs=DIR/call184` reads them (`meta.txt`: `rows C I bf16|f32 rowsOfTheCall`; `x.bf16` or `x.f32`;
`ln_scale.f32`; `ln_offset.f32`; `w1.f16`; `w2.f16`).

## Timing

`hipEvent` pairs around each launch on the harness stream, after the copy that restores `x` (outside the timed span);
`--warmup` launches then `--iters` timed launches, `--repeats` rounds alternating the baseline and the candidate (which
goes first alternates too). Reported: median, p10, p90 and min, TFLOP/s counting `6 C I` FLOP a row against
MI355X's 2500 TFLOP/s dense FP16 matrix peak, and the bandwidth of reading and writing `x` once.
The inputs are the same buffers every launch and caches are not flushed between them.

## Baseline

On HIP `ccMajor()` is 7, so `fusedTransitionRaw` takes the one-stage, register-staged form written for a T4 once a
call has at least 3393 rows: `fusedTransitionK<128, 4, false, 1, 16, PT, 1>` (64-row blocks of 128 threads, two
wavefronts each holding two of the kernel's 32-lane warps), its m16n8k16 products and ldmatrix loads emulated on the
matrix cores through `af3/src/mfma.cuh`. Every trunk call of a fold takes it (`n * n` rows).

One MI355X, ROCm from TheRock 10.1.0 (HIP 7.16.26385), `bench` defaults (3 repeats of 3 warm-up and 10 timed launches),
typical random inputs:

| tokens | rows | pair | median ms | p10-p90 ms | TFLOP/s |
|---:|---:|---|---:|---:|---:|
| 1208 | 1,459,264 | bf16 | 19.70 | 19.68-19.74 | 29.1 |
| 4967 | 24,671,089 | bf16 | 326.96 | 326.69-327.22 | 29.7 |
| 4967 | 24,671,089 | f32 | 328.57 | 328.39-328.91 | 29.5 |

rocprofv3 on cf-af3 gives 19.57 ms and 328.83 ms per call at the same sizes (208 trunk calls a fold).
