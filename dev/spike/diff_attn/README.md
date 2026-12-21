# Diffusion token attention harness (MI355X)

A standalone harness for cf-af3's diffusion transformer token attention on AMD Instinct MI355X (gfx950), so that
faster versions can be written against one fixed definition of correctness and timing. The baseline is the kernel
cf-af3 runs today, called exactly as `af3/src/diffusion.cuh` calls it. In a 200-step, 5-sample fold it is 6.4% of
cf-af3's kernel time at 4967 tokens and 12.9% at 1208 (4800 launches, 24 blocks a step).

## The computation

For one sample `r` (a grid row), head `h`, query `i`:

```text
s[j]   = scale * dot(q[r,i,h,:] + qb[h,:], k[r,j,h,:]) + ln(2) * bias[h,i,j]      for every key j < n
p      = softmax_j(s)
out[r,i,h,:] = sigmoid(g[r,i,h,:]) * sum_j p[j] * v[r,j,h,:]
```

`scale = 1/sqrt(48)`; `qb` is the query projection's bias (f32), which cf-af3 adds here rather than in the
projection. The bias is the pair bias of the block, shared by every sample and stored in log2 units (the natural-log
bias times `log2(e)`), which is why `ln(2)` appears above. There is no mask: cf-af3 passes none when every token is
real, which is the case for these folds; a masked call, a query range split over several GPUs, and the f32 path
(`--exact`) are other kernels and not covered here.

Shapes: `heads = 16`, head dim `D = 48` (`W = heads * D = 768`), `n` tokens, `rows` = the diffusion samples
(`--samples`, 5 by default; the harness default too).

## Layouts (all f16 unless noted, contiguous, little-endian)

| tensor | shape | notes |
|---|---|---|
| `qkvg` | `[rows][n][4W]` | per token: q, k, v, gate logits, each `W` wide; head `h` at `[hD, hD + D)` within each. The buffer has 128 positions of slack past the end. |
| `bias` | `[heads][n][biasStride]` | `bias[h][i][j]`, query `i`, key `j`; `biasStride` = `n` rounded up to 32 up to 192 tokens, to 8 above; the padding columns are not initialized by cf-af3 |
| `qBias` | `[W]` f32 | |
| `out` | `[rows][n][W]` | |

## The candidate interface

`diff_attn.h`: implement

```cpp
void diffAttnCandidate(const DiffAttnArgs& args);   // asynchronous, on args.stream
const char* diffAttnCandidateName();
```

in one source file and build with `CANDIDATE=path/to/it.cu bash build.sh`. The file is included into `bench.cu`
(cf-af3's headers define non-inline kernels, so a second translation unit that includes them would not link) after
`af3/src/flash.cuh`, with cf-af3's own flags. A candidate must not change its inputs, must give the same output on
every call, must handle any `n` and `rows`, and must ignore the bias padding columns and the `qkvg` slack whatever
they hold.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=dev/spike/diff_attn/candidate_a.cu bash dev/spike/diff_attn/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate
./bench --n=1208 --impl=candidate --scales=wide --no-time
./bench --inputs=DUMP_DIR --impl=candidate         # real activations, see below
./bench --sweep --impl=candidate                   # awkward sizes and known-answer inputs
./bench --padtest --impl=candidate                 # NaN, Inf and 65504 in the padding
```

Options: `--rows=R` (default 5), `--heads=H` (default 16), `--seed=S`, `--case=random|uniform|onekey`,
`--warmup=3 --iters=10 --repeats=3`, `--no-time`, `--no-qbias` (pass no query bias, as cf-af3 does for a model with a
q/k LayerNorm; also applies to `--sweep`).

Run it on one MI355X with nothing else on that GPU. The build takes about a minute; each `bench` run takes seconds.

## Correctness

Before anything is timed, `bench` runs the baseline and the chosen implementation once each and:

- computes an fp64 reference (`reference.cuh`, on the GPU, from the same f16 inputs) for every row, query and head,
  and compares: relative RMS error, max abs error over max |ref|, cosine;
- compares the implementation's output against the baseline's;
- runs the implementation a second time and requires the output to be bitwise identical.

The bar (constants at the top of `bench.cu`), against fp64:

- relative RMS error at most `4e-3`, and no more than the baseline's on the same inputs for real activations
  (`--inputs`), or 1.05 times it for generated ones; but never asked to be below 3 times the f16 storage floor (the
  error of the exact result rounded to f16, printed), which is where both kernels sit on real activations;
- max abs error at most `2e-2` of max |ref|;
- no non-finite value, relative RMS difference from the baseline at most `8e-3`, and the repeat run identical.

Why 1.05 for generated inputs: two kernels with the same arithmetic (f16 Q after the query bias, f32 scores and
statistics, f16 P) land within a few percent of each other there, in either direction; on the wide random inputs a
native-MFMA kernel measured 1.002 to 1.013 times the baseline's error in four of 87 cases and below it in the rest.

The baseline's error, relative RMS against fp64: 2.1e-4 to 2.3e-4 on real activations, 1.02 to 1.10 times the
storage floor (2.07e-4); 3.9e-4 and 4.3e-4 on the typical random inputs at 1208 and 4967 tokens; 6.5e-4 and 6.9e-4 on
the wide ones.

Input scales: `--scales=typical` (q, k, v standard deviation 1, gate 2, bias 2 in log2 units, query bias 0.5) and
`--scales=wide` (q and k 3, bias 8, gate 3: scores of standard deviation about 10, a softmax dominated by a few
keys).

Known-answer inputs (`--case=`), which also check the fp64 reference itself (it must match the exact answer to
1e-12); the query bias is zero in both: `uniform` zeroes q and the bias, so every score is equal and the output is
`sigmoid(g) * mean_j v`; `onekey` sets the bias to -30000 (log2 units) except at one key per query (key
`(7 i + 3) mod n` for query `i`), so the softmax is exactly one-hot and the output is `sigmoid(g) * v` at that key.

`--sweep` runs the check (no timing) over `n` in {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 97, 127,
128, 129, 191, 192, 193, 255, 257, 1000, 1025, 1699, 1700, 1701}, rows in {1, 2, 5} and four inputs (typical and
wide random, uniform, onekey): sizes on both sides of the tile sizes, of the bias stride's change at 192 tokens and of
the baseline's change of key tile at 1700 tokens. One row of at most 192 tokens goes to cf-af3's other kernel,
`flashSplitHalf`, which is then the baseline.

`--padtest` runs the implementation at 16 sizes with the bias padding columns `n..biasStride-1` and the `qkvg`
slack past the last row set to zero, then to NaN, +Inf, -Inf and 65504, and requires every output finite and bitwise
identical to the zero run.

### Real activations

`af3/src/diffusion.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_DIFF_ATTN=DIR` and it logs
every f16 token attention call to stderr and writes the inputs of the calls listed in `CF_DUMP_DIFF_ATTN_AT`
(comma-separated, counted from 0; 24 a diffusion step) to `DIR/call<k>/`, then exits after the last. `bench
--inputs=DIR/call<k>` reads them (`meta.txt`: `n rows heads D biasStride hasQBias`; `qkvg.f16`; `bias.f16`;
`qbias.f32`). Such dumps are 35 MiB (`qkvg`) + 45 MiB (`bias`) at 1208 tokens and 146 + 753 MiB at 4967; they are not
in the repository. The ones measured here: openbind0 folds of 7MNL (1208 tokens) and 8UQ5 chain A (4967 tokens),
`--recycles=3 --samples=5 --steps=10 --seed=1`, calls 12 (step 0, block 12) and 227 (step 9, block 11).

## Timing

`hipEvent` per launch on the harness stream, `--warmup` launches then `--iters` timed launches, `--repeats` rounds;
with `--impl=candidate` the rounds alternate the baseline and the candidate (which goes first alternates too).
Reported: median, p10, p90 and min over all timed launches, and TFLOP/s counting `4 * D * heads * rows * n^2` FLOP
(q.k and p.v, multiply and add) against MI355X's 2500 TFLOP/s dense FP16 matrix peak. The inputs are the same
buffers every launch and caches are not flushed between launches.

## Baseline

One MI355X, ROCm from TheRock 10.1.0 (HIP 7.16.26385, AMD clang 24.0.0git `d6f6cb69`), 5 rows, 5 repeats of 3
warm-up and 10 timed launches:

| tokens | inputs | median ms | p10-p90 ms | TFLOP/s | % of FP16 matrix peak |
|---:|---|---:|---:|---:|---:|
| 1208 | typical random | 0.687 | 0.683-0.711 | 32.6 | 1.31 |
| 1208 | fold, call 12 | 0.688 | 0.682-0.716 | 32.6 | 1.30 |
| 4967 | typical random | 13.27 | 13.23-13.30 | 28.6 | 1.14 |
| 4967 | fold, call 12 | 13.28 | 13.25-13.30 | 28.5 | 1.14 |

rocprofv3 on cf-af3 gives 0.732 ms and 13.28 ms per launch in a fold at these sizes.

## mfma_chain.cu

A probe of an MI355X behaviour that the first native-MFMA candidate ran into: a `v_mfma_f32_16x16x16_f16` that
accumulates directly onto a `v_mfma_f32_16x16x32_f16`'s result, or the other way round, with nothing between them,
gives wrong sums for some elements (7.7-8.5% and 1.5-2.3% of them here, varying a little from run to run); a chain of x16
products, an x32 followed by an x32, and an x32 and an x16 separated by 16 wait states are exact. The CDNA4 ISA guide
gives both instructions 4 passes, which needs no wait states for that dependency, and the compiler inserts none. The
inputs are small integers, so every sum is exact in f32.

```bash
hipcc -O3 --offload-arch=gfx950 dev/spike/diff_attn/mfma_chain.cu -o mfma_chain && ./mfma_chain
```
