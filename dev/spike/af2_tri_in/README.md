# AlphaFold 2 triangle multiplication input-stage harness (MI355X)

A standalone harness for the input stage of cf-af2's triangle multiplication on AMD Instinct MI355X (gfx950), so that
faster versions can be written against one fixed definition of correctness and timing. The baseline is the kernel
cf-af2 runs on HIP, called exactly as `af2/src/evoformer.cuh` (`triangleMultiplication`, the
`FAST && C == 128 && triFusedFits<bf16>()` branch) calls it: `triInRaw<bf16, BIAS = true>` on an f32 pair. That
branch tries `triInSets` first, which applies only where `smallSetsCard()` holds (never on HIP), so the baseline here
is `triInRaw` alone. It runs twice per Evoformer block (the outgoing and the incoming direction).

It is the cf-af3 harness (`dev/spike/trimul` on the `perf-spike/trimul-harness` branch) with AlphaFold 2's
differences: the projections carry biases (`TriInArgs::bias`, added in fp64 by the reference), the pair is f32 only
(no `--pair`), the dumps are cf-af2's, and `--n` defaults to 816 (the length of the real fold dumped).

## The computation

For each pair `(i, j)` of the `n x n` pair, with `x` its 128 channels:

```text
xn     = LayerNorm(x) * lnScale + lnOffset                                     (eps 1e-5)
y      = xn Wpg + bias[0 .. 4C)                                                ([C][4C]: projection | gate)
a[ch]  = y[2ch]     * sigmoid(y[2C + 2ch])     * mask(i, j)
b[ch]  = y[2ch + 1] * sigmoid(y[2C + 2ch + 1]) * mask(i, j)
t2     = xn Wg + bias[4C .. 5C)                                                ([C][C]: the output stage's gate logits)
```

`a` and `b` feed the contraction (a batched GEMM over the channels), `t2` the output stage. They live in a padded
plane, `np = n` rounded up to 8, row `q = i * np + j`, and the plane's padding rows of `a` and `b` must be zero (the
contraction sums over them).

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `pair` | `[n * n][C]` | f32 | pair `(i, j)` at row `i * n + j` |
| `mask` | `[n * n]` | f32 | or none |
| `wpg` | `[C][4C]` | f16 | columns `2ch`, `2ch + 1`: channel `ch`'s a and b; the gates `2C` on |
| `wg` | `[C][C]` | f16 | |
| `bias` | `[5C]` | f32 | `wpg`'s columns' biases in its order, then the gating linear's |
| `a`, `b` | `[C][np * np]` | bf16 | channel-major |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows unconstrained |

## The candidate interface

`trimul.h`: implement `triInCandidate(const TriInArgs&)` (asynchronous, on `args.stream`) and
`triInCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is
included at the end of `bench.cu` (the af3/src headers define non-inline kernels). `candidate_stub.cu`, the default,
makes the baseline's call.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=/abs/path/to/candidate.cu bash build.sh
./bench --impl=candidate                                     # generated inputs, n 816
./bench --n=1600 --impl=candidate
./bench --inputs=DUMP_DIR/call0 --impl=candidate --check-rows=0   # real activations, every row
./bench --sweep --impl=candidate                             # awkward sizes, masks, known-answer inputs
./bench --padtest --impl=candidate                           # NaN and Inf in masked pairs
```

Options: `--scales=typical|wide`, `--case=random|constant`, `--mask=none|ones|random`, `--seed=S`,
`--check-rows=K` (rows against fp64; 0 is all, default 65536), `--warmup=3 --iters=10 --repeats=3`, `--no-time`,
`--no-baseline` (with `--no-time`). `--ref=ln16` rounds the reference's LayerNorm output to f16, as the kernels do;
each output then also reports how many of its elements are not the reference rounded once.

Generated inputs: the cf-af3 harness's pair, weights and masks, plus biases drawn from N(0, 0.1^2).

## Correctness

Before anything is timed, `bench` runs the baseline once and the chosen implementation twice (outputs prefilled with
NaN, so an unwritten element shows), computes an fp64 reference on the GPU (`reference.cuh`) for the checked rows, and
requires, for each of `a`, `b` and `t2` (constants at the top of `bench.cu`):

- relative RMS error against fp64 no more than the baseline's on real activations (1.05 times it on generated inputs),
  but never asked to be below 1.5 times the storage floor (the error of rounding the exact values to bf16 or f16);
- no element off by more than `2e-2` of max |ref| and one unit in the last place;
- the whole planes within relative RMS `1e-2` of the baseline's, and no non-finite value in a real row;
- the second run bitwise identical to the first, `a` and `b` zero in every padding row;
- `a` and `b` exactly zero at masked pairs, also when the pair holds NaN or Inf there (`--padtest`; the baseline
  multiplies by the mask and so passes NaN on, which is reported and not required of it).

`--sweep` checks every row for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 127, 128,
129, 191, 255, 256, 257, 300} and four input cases (typical random, wide random with a random mask, constant rows with
a mask of ones, typical with a random mask): 108 cases.

### Real activations

`af2/src/evoformer.cuh` has a development hook on this branch: run cf-af2 with `CF_DUMP_AF2TRI=DIR` and it logs every
fused 128-channel triangle multiplication call and writes calls `CF_DUMP_AF2TRI_AT` and the next (counted from 0) to
`DIR/call<k>/`. This harness reads `meta.txt` (`n C f32 outgoing|incoming mask|nomask inplace|dst`), `pair.f32`,
`mask.f32` (when `mask`), `ln_scale.f32`, `ln_offset.f32`, `wpg.f16`, `wg.f16` and `bias.f32`; the output stage's
files in the same directory are `af2_tri_out`'s.

## Timing

`hipEvent` pairs around each launch on the harness stream; `--warmup` launches then `--iters` timed launches,
`--repeats` rounds alternating the baseline and the candidate. Reported: median, p10, p90 and min; TFLOP/s counting
`2 C 5C` FLOP a padded row against MI355X's 2500 TFLOP/s dense FP16 matrix peak; and the bandwidth of reading the f32
pair and writing `a`, `b` and `t2`.
