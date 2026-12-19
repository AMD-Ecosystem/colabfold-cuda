# Triangle multiplication output-stage harness (MI355X)

A standalone harness for the output stage of cf-af3's triangle multiplication on AMD Instinct MI355X (gfx950), so that
faster versions can be written against one fixed definition of correctness and timing. The baseline is the kernel
cf-af3 runs today, called exactly as `af3/src/pairtrack.cuh` calls it on HIP. It runs twice per pair block (the
outgoing and the incoming direction); in a fold it was 1.6% of cf-af3's kernel time at 4967 tokens and 3.6% at 1208.

## The computation

For each pair `(i, j)` of the `n x n` pair, at row `q = i * np + j` of the padded plane (`np` = `n` rounded up to 8):

```text
xn          = LayerNorm(prod[:, q]) * cnScale + cnOffset         (the centre norm, eps 1e-5)
pair[i, j] += (xn Wout) * sigmoid(t2[q])                         (Wout [C][C])
```

`prod` is the contraction's output (the batched GEMM over channels of the input stage's `a` and `b`), `t2` the input
stage's gate logits.

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `prod` | `[C][np * np]` | bf16 | channel-major; padding rows may hold anything |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows may hold anything |
| `wout` | `[C][C]` | f16 | |
| `pair` | `[n * n][C]` | bf16 (trunk) or f32 | updated in place; nothing else may be written |

## The candidate interface

`tri_out.h`: implement `triOutCandidate(const TriOutArgs&)` (asynchronous, on `args.stream`) and
`triOutCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`.

## Building and running

```bash
CANDIDATE=$PWD/dev/spike/tri_out/candidate_a.cu bash dev/spike/tri_out/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate [--pair=f32]
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0 [--pair=f32]   # real activations
./bench --sweep --impl=candidate
./bench --padtest --impl=candidate
```

Options: `--scales=typical|wide`, `--case=random|constant`, `--seed=S`, `--check-rows=K` (pairs against fp64; 0 is
all, default 65536), `--warmup=3 --iters=10 --repeats=3`, `--no-time`.

`--ref=ln16` rounds the reference's LayerNorm output to f16, as the kernels do, so that the comparison sees the
projection's arithmetic (its accumulation and the output's rounding) rather than the LayerNorm's f16 rounding; each
output then also reports how many of its elements are not the reference rounded once.

## Correctness

Before anything is timed, `bench` runs the baseline once and the implementation twice, each on a fresh copy of the
pair followed by 4096 elements of slack, and:

- computes the fp64 update `u` of the checked pairs (`reference.cuh`, on the GPU) from the stored inputs and compares
  each implementation's update `out - x` against it, with the storage floor (the error of storing the exact `x + u`);
- compares the implementation's whole update against the baseline's, requires the second run to be bitwise
  identical and the slack unchanged.

The bar (constants at the top of `bench.cu`):

- relative RMS error of the update no more than the baseline's on real activations (1.05 times it on generated
  inputs), never asked to be below 1.5 times the storage floor;
- no more elements off by more than `2e-2` of max |u| and one unit in the last place of the output than the baseline
  has;
- the whole update within relative RMS `1e-2` (or twice the floor rule's) of the baseline's, and no non-finite value.

On a bf16 pair the storage floor is most of the update's error (the update is small next to the pair: relative RMS
0.16 to 0.32 on the dumps below, the baseline's equal to it to four digits). Those runs check the plumbing; the same
dumps widened to f32 (`--pair=f32`) check the arithmetic, with a floor near 5e-6 and the baseline at 1.8e-4.

`--sweep` checks every pair for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 255, 257,
300}, three input cases (typical and wide random, constant product rows: the centre norm's epsilon path) and both pair
types: 126 cases. `--padtest` puts NaN, Inf and -Inf in the padding rows of `prod` and `t2` and requires the output to
be bitwise the same as with clean padding.

### Real activations

The triangle multiplication input harness's dumps (`dev/spike/trimul`, `CF_DUMP_TRIMUL`) hold the output stage's
inputs of the same calls: `prod.bf16` (`[C][m * m]`), `t2.f16`, `cn_scale.f32`, `cn_offset.f32` and `wout.f16`, with
the pair before the update. `bench --inputs=DIR/call368` reads them and pads the plane to `np`.

## Timing

`hipEvent` pairs around each launch, after the copy that restores the pair (outside the timed span); `--warmup`
launches then `--iters` timed launches, `--repeats` rounds alternating the baseline and the candidate. Reported:
median, p10, p90 and min; TFLOP/s counting `2 C^2` FLOP a padded row; the bandwidth of reading `prod`, `t2` and the pair
and writing the pair once.

## Baseline

`triOutRaw<bf16>` launches `triOutPK<128, 8, __hip_bfloat16, false, PT>` (persistent, 128-row tiles of 256 threads,
the whole output projection in LDS), its m16n8k16 products and ldmatrix loads emulated on the matrix cores through
`af3/src/mfma.cuh`.

One MI355X, ROCm from TheRock 10.1.0, `bench` defaults, typical random inputs:

| tokens | pair | median ms | p10-p90 ms | TFLOP/s |
|---:|---|---:|---:|---:|
| 1208 | bf16 | 2.352 | 2.340-2.358 | 20.3 |
| 4967 | bf16 | 38.95 | 38.90-38.99 | 20.8 |
| 4967 | f32 | 36.92 | 36.87-36.98 | 21.9 |

rocprofv3 on cf-af3 gives 2.333 ms and 39.10 ms per call at the same sizes (416 calls a fold).
