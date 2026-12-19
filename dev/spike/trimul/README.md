# Triangle multiplication input-stage harness (MI355X)

A standalone harness for the input stage of cf-af3's triangle multiplication on AMD Instinct MI355X (gfx950), so that
faster versions can be written against one fixed definition of correctness and timing. The baseline is the kernel
cf-af3 runs today, called exactly as `af3/src/pairtrack.cuh` calls it on HIP. It runs twice per pair block (the
outgoing and the incoming direction); in a fold it was 3.8% of cf-af3's kernel time at 4967 tokens and 8.3% at 1208.

## The computation

For each pair `(i, j)` of the `n x n` pair, with `x` its 128 channels:

```text
xn     = LayerNorm(x) * lnScale + lnOffset                 (eps 1e-5)
y      = xn Wpg                                            ([C][4C]: projection | gate)
a[ch]  = y[2ch]     * sigmoid(y[2C + 2ch])     * mask(i, j)
b[ch]  = y[2ch + 1] * sigmoid(y[2C + 2ch + 1]) * mask(i, j)
t2     = xn Wg                                             ([C][C], the output stage's gate logits)
```

`a` and `b` feed the contraction (a batched GEMM over the channels), `t2` the output stage. They live in a padded
plane, `np = n` rounded up to 8, row `q = i * np + j`, and the plane's padding rows of `a` and `b` must be zero (the
contraction sums over them). In the folds dumped here cf-af3 passes no mask (every token real).

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `pair` | `[n * n][C]` | bf16 (trunk) or f32 | pair `(i, j)` at row `i * n + j` |
| `mask` | `[n * n]` | f32 | or none |
| `wpg` | `[C][4C]` | f16 | columns `2ch`, `2ch + 1`: channel `ch`'s a and b; the gates `2C` on |
| `wg` | `[C][C]` | f16 | |
| `a`, `b` | `[C][np * np]` | bf16 | channel-major |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows unconstrained |

## The candidate interface

`trimul.h`: implement `triInCandidate(const TriInArgs&)` (asynchronous, on `args.stream`) and
`triInCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is
included into `bench.cu` (cf-af3's headers define non-inline kernels) with cf-af3's own flags.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=$PWD/dev/spike/trimul/candidate_a.cu bash dev/spike/trimul/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0    # real activations, every row
./bench --sweep --impl=candidate                             # awkward sizes, masks, known-answer inputs
./bench --padtest --impl=candidate                           # NaN and Inf in masked pairs
```

Options: `--pair=bf16|f32`, `--scales=typical|wide`, `--case=random|constant`, `--mask=none|ones|random`,
`--seed=S`, `--check-rows=K` (rows against fp64; 0 is all, default 65536), `--warmup=3 --iters=10 --repeats=3`,
`--no-time`. At 4967 tokens the pair is 6.3 GB in bf16 and the harness holds three sets of outputs (19 GB each).

`--ref=ln16` rounds the reference's LayerNorm output to f16, as the kernels do, so that the comparison sees the
projection's arithmetic (its accumulation and the output's rounding) rather than the LayerNorm's f16 rounding; each
output then also reports how many of its elements are not the reference rounded once.

## Correctness

Before anything is timed, `bench` runs the baseline once and the chosen implementation twice (outputs prefilled with
NaN, so an unwritten element shows), and:

- computes an fp64 reference on the GPU (`reference.cuh`) for the checked rows from the stored inputs, and compares
  `a`, `b` and `t2` of each implementation against it (relative RMS error, max abs error over max |ref|), with the
  storage floor (the error of rounding the exact values to bf16 or f16);
- compares the implementation's whole planes against the baseline's;
- requires the second run to be bitwise identical to the first, and `a` and `b` to be zero in every padding row.

The bar (constants at the top of `bench.cu`), for each of `a`, `b` and `t2`:

- relative RMS error against fp64 no more than the baseline's on real activations (1.05 times it on generated inputs,
  where the two sit at the storage floor and a different but equally valid order of the f32 sums moves the fourth
  digit), but never asked to be below 1.5 times the storage floor;
- no element off by more than `2e-2` of max |ref| and one unit in the last place;
- the whole planes within relative RMS `1e-2` of the baseline's, and no non-finite value in a real row;
- `a` and `b` exactly zero at masked pairs, also when the pair holds NaN or Inf there (`--padtest`; the baseline
  multiplies by the mask and so passes NaN on, which is reported and not required of it).

`--sweep` checks every row for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 127, 128,
129, 191, 255, 256, 257, 300}, four input cases (typical random, wide random with a random mask, constant rows with a
mask of ones, typical with a random mask) and both pair types: 216 cases. Constant rows have zero variance, so the
LayerNorm gives its offset (the epsilon path).

### Real activations

`af3/src/fusedtriangle.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_TRIMUL=DIR` and it logs
every `triIn128` call and writes the inputs of calls `CF_DUMP_TRIMUL_AT` and the next (counted from 0), restricted to
the top-left `m x m` pairs (`m = min(n, CF_DUMP_TRIMUL_N)`, default 1024), to `DIR/call<k>/`, with the output stage's
inputs of the same calls (`prod.bf16`, `t2.f16`, `cn_scale.f32`, `cn_offset.f32`, `wout.f16`), and exits after the
second. `bench --inputs=DIR/call368` reads `meta.txt` (`m C bf16|f32 n`), `pair.bf16` or `pair.f32`, `mask.f32` if
present, `ln_scale.f32`, `ln_offset.f32`, `wpg.f16` and `wg.f16`.

## Timing

`hipEvent` pairs around each launch on the harness stream; `--warmup` launches then `--iters` timed launches,
`--repeats` rounds alternating the baseline and the candidate. Reported: median, p10, p90 and min; TFLOP/s counting
`2 C 5C` FLOP a padded row against MI355X's 2500 TFLOP/s dense FP16 matrix peak; and the bandwidth of reading the
pair and writing `a`, `b` and `t2` once. Caches are not flushed between launches.

## Baseline

`triInRaw<bf16>` launches `triInK<128, 8, __hip_bfloat16, false, PT>` (128-row blocks of 256 threads, the weights
streamed through LDS 32 columns a stage) once the plane has at least 54 such blocks, its m16n8k16 products and
ldmatrix loads emulated on the matrix cores through `af3/src/mfma.cuh`.

One MI355X, ROCm from TheRock 10.1.0, `bench` defaults, typical random inputs, bf16 pair:

| tokens | padded rows | median ms | p10-p90 ms | TFLOP/s |
|---:|---:|---:|---:|---:|
| 1208 | 1,459,264 | 5.375 | 5.364-5.401 | 44.5 |
| 4967 | 24,681,024 | 89.30 | 89.13-89.60 | 45.3 |

rocprofv3 on cf-af3 gives 5.453 ms and 89.98 ms per call at the same sizes (416 calls a fold).

## The matrix cores' accumulation

`mfma_acc.cu` measures how an f16 MFMA (`v_mfma_f32_16x16x32_f16` and `v_mfma_f32_16x16x16_f16`) adds its products and
its C operand, on known inputs and on random ones, against the exact sum rounded once, and compares a K = 128 dot
product accumulated through C with one whose MFMAs start from zero and are added in f32:

```bash
hipcc -O3 --offload-arch=gfx950 dev/spike/trimul/mfma_acc.cu -o mfma_acc && ./mfma_acc
```
