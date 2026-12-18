# Triangle attention harness (MI355X)

A standalone harness for cf-af3's triangle attention kernel on AMD Instinct MI355X (gfx950), so that faster
versions can be written against one fixed definition of correctness and timing. The baseline is the kernel cf-af3
runs today, called exactly as `af3/src/pairtrack.cuh` calls it. At 4967 tokens it is about 72% of cf-af3's kernel
time.

## The computation

AF3's triangle attention, starting and ending node, has the same inner kernel; the directions differ only in how
the inputs were projected (the ending node reads the pair transposed and swaps the bias), which happens before this
kernel. For one grid row `r` (a row of the pair, or a column for the ending node), head `h`, query `i`:

```text
s[j]   = scale * dot(q[r,i,h,:], k[r,j,h,:]) + ln(2) * bias[h,i,j]      for every key j < n
p      = softmax_j(s)
out[r,i,h,:] = sigmoid(g[r,i,h,:]) * sum_j p[j] * v[r,j,h,:]
```

`scale = 1/sqrt(32)`. The bias is shared by every row and stored in log2 units (the natural-log bias times
`log2(e)`), which is why `ln(2)` appears above: the kernel works in base 2, `softmax2(scale * log2(e) * q.k + bias)`.
There is no mask: cf-af3 passes none when every token is real, which is the case for these folds.

Shapes: `heads = 4`, head dim `D = 32` (`W = heads * D = 128`), `n` tokens. cf-af3 launches the `n` rows of one
direction in chunks of `rows = min(n, max(256, 2^19 / n))` rows (434 at 1208 tokens, 256 at 4967), with memory to
spare.

## Layouts (all f16, contiguous, little-endian)

| tensor | shape | notes |
|---|---|---|
| `qkvg` | `[rows][n][4W]` | per position: q, k, v, gate logits, each `W` wide; head `h` at `[hD, hD + D)` within each. The gate bias is already added. The buffer has 128 positions of slack past the end. |
| `bias` | `[heads][n][biasStride]` | `bias[h][i][j]`, query `i`, key `j`; `biasStride = n` rounded up to 8, padding columns zero |
| `out` | `[rows][n][W]` | |

## The candidate interface

`tri_attn.h`: implement

```cpp
void triAttnCandidate(const TriAttnArgs& args);   // asynchronous, on args.stream
const char* triAttnCandidateName();
```

in one source file and build with `CANDIDATE=path/to/it.cu bash build.sh`. The file is compiled with the same flags
as cf-af3 (including `-include hip/cuda_to_hip.h`), so it may include `af3/src` headers, but it does not have to.
Then `bench --impl=candidate` checks it and, if it passes, times it interleaved with the baseline. A candidate must not
change `qkvg` or `bias`, must give the same output on every call, and must handle any `n` (not only multiples of a
tile size) and any `rows`.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=my_kernel.cu bash dev/spike/tri_attn/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate
./bench --n=1208 --impl=candidate --scales=wide --check-rows=8 --no-time
./bench --inputs=DUMP_DIR --impl=candidate --no-time        # real activations, see below
```

Options: `--rows=R` (default cf-af3's chunk), `--seed=S`, `--check-rows=K` (rows compared against fp64, default 4:
the first, second, last, and evenly spaced ones), `--warmup=3 --iters=10 --repeats=3`, `--no-time`.

Run it on one MI355X with nothing else on that GPU. On a Spur (Slurm-like) cluster that is one job with
`--gres=gpu:mi355x:1`, a short time limit, building inside the job's container with the toolchain on PATH; the build
takes about a minute and each `bench` run a few seconds to tens of seconds (the fp64 reference dominates at 4967).

Other binaries: `shim_probe` (throughput of the matrix-core layer's pieces, see below), `ablate1`/`ablate2 N ROWS`
(timing ablations; wrong results), `asm_stats.py LISTING.s KERNEL` (static instruction mix from `--save-temps`).

## Correctness

Before anything is timed, `bench` runs the baseline and the chosen implementation once each and:

- computes an fp64 reference (`reference.cuh`, from the same f16 inputs) for the checked rows, every query and head,
  and compares: relative RMS error, max abs error over max |ref|, cosine;
- compares the implementation's whole output against the baseline's;
- runs the implementation a second time and reports whether the output is identical.

The bar (constants at the top of `bench.cu`), all on the checked rows against fp64 unless noted:

- relative RMS error at most `4e-3`, and at most 1.5 times the baseline's on the same inputs;
- max abs error at most `2e-2` of max |ref|;
- no non-finite value anywhere, and relative RMS difference from the baseline over all rows at most `8e-3`.

Where the numbers come from: storing the exact result in f16 gives a relative RMS error of 2.1e-4 (printed as the
"f16 storage floor"). The baseline holds the scores in f16 (an f16 accumulator for q.k, in log2 units, plus the f16
bias) and P in f16, so its error is a few times that floor: relative RMS 5.0e-4 to 5.5e-4 on real activations at
1208 tokens and 4.4e-4 to 4.5e-4 at 4967; 1.4e-3 and 1.6e-3 on the typical random inputs at 1208 and 4967 tokens;
2.6e-3 and 3.0e-3 on the wide ones. The fixed bar admits those numerics on every input set and refuses anything
coarser than the kernel cf-af3 ships; the 1.5x rule keeps a candidate from spending that room on lower precision
where the baseline is far below it, as on real activations (where it is the binding limit, about 7e-4). A kernel
with f32 scores should land under the baseline's error. The "wide" input set (`--scales=wide`: score standard
deviation about 10, a softmax dominated by a few keys, f16 scores past 50) is the ill-conditioned end; check it too.

Input scales. The default random inputs (`--scales=typical`: q, k, v standard deviation 1, gate 2, bias 2 in log2
units) have smaller scores than a real fold's, but a flatter softmax, and the baseline's error on them is larger.
In a dump of 7MNL (1208 tokens) at the last recycle's 25th pair
block, q, k, v and gate have standard deviations 1.0 to 1.5 (|x| up to 12), the bias 2.0 to 2.7 (log2 units, mean -3
to -5.5, |b| up to 19), the scores per query span about 21 in log2 units, and a query's softmax has 9 to 49 effective
keys of 1208 (the mean of 1 / sum p^2) with a largest weight of 0.26 to 0.57.

### Real activations

`af3/src/pairtrack.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_TRI_ATTN=DIR` and it writes the
first chunk's inputs at grid attention calls `CF_DUMP_TRI_ATTN_AT` and the next (counted from 0 over the fused grid
attention calls of the run; with no templates, 104 a trunk pass: 4 MSA-module blocks and 48 pair blocks, so 368 and 369 are the 25th
pair block's starting and ending node in the fourth pass), the first `CF_DUMP_TRI_ATTN_ROWS` rows (default 64), and
exits. `bench --inputs=DIR/call368` reads them (`meta.txt`: `n rows heads biasStride`; `qkvg.f16`; `bias.f16`). Such
dumps are 87 MiB at 1208 tokens and 499 MiB at 4967; they are not in the repository.

## Timing

`hipEvent` per launch on the harness stream, `--warmup` launches then `--iters` timed launches, `--repeats` rounds;
with `--impl=candidate` the rounds alternate the baseline and the candidate (which goes first alternates too). Reported:
median, p10, p90 and min over all timed launches, TFLOP/s counting `4 * D * heads * rows * n^2` FLOP (q.k and p.v,
multiply and add) against MI355X's 2500 TFLOP/s dense FP16 matrix peak, and the per-direction time scaled to `n` rows.
The inputs are the same buffers every launch and caches are not flushed between launches; in a fold every chunk of a
direction reads the same bias too (`4 n^2` halves, 188 MiB at 4967 tokens).

## Baseline

One MI355X, ROCm from TheRock 10.1.0 (HIP 7.16.26385, AMD clang 24.0.0git `d6f6cb69`), `bench` defaults (3 repeats
of 3 warm-up and 10 timed launches), typical random inputs:

| tokens | rows a launch | median ms | p10-p90 ms | TFLOP/s | % of FP16 matrix peak | per direction s |
|---:|---:|---:|---:|---:|---:|---:|
| 1208 | 434 | 8.650 | 8.637-8.662 | 37.5 | 1.50 | 0.024 |
| 4967 | 256 | 81.13 | 80.98-81.26 | 39.9 | 1.59 | 1.574 |

The time does not depend on the input values (no data-dependent branch in this form). It matches the kernel in a
fold: rocprofv3 on cf-af3 at 4967 tokens gives 81.3 ms per 256 rows (719.0 s over 9120 launches covering
456 x 4967 rows) and 1.577 s per direction in the trunk.

`--impl=twostage` (the cp.async form cf-af3 takes on NVIDIA, 64-key tiles, speculative softmax; on HIP its copies
are synchronous) is 116% of the baseline's time at both sizes.

## Where the baseline's time goes

What runs: on HIP `ccMajor()` is 7, so cf-af3 takes the register-staged one-stage form written for a T4
(`flashGrid2R<32, 2, 32, 2, 2, false, true, half, false>`): 128 threads (two wavefronts, each holding two of the
kernel's 32-lane warps), 32-key tiles, 236 VGPRs and 176 bytes of scratch a lane (spills), so 2 wavefronts a SIMD. Its
matrix work is written as CUDA `mma.sync.m16n8k16` and `ldmatrix`, which on gfx950 become:

- `lfMfma16816` (`af3/src/mfma.cuh`) for every m16n8k16: two `v_mfma_f32_16x16x16_f16` (half of each result used),
  10 `ds_bpermute`, 4 DPP moves and about 12 selects. The scores also convert their f16 accumulator to f32 and back
  around every call (`mma16816h`), and the softmax row sums are an extra m16n8k16 against a ones matrix.
- `ldsm4` / `ldsm4t` emulations (`af3/src/flash.cuh`): 4 shuffles and 4 LDS reads, or 8 shuffles and 8 16-bit reads.

Counts per wavefront per 32-key tile (64 queries x 32 keys of one row and head), from hardware counters at 1208
tokens (rocprofv3 `--pmc`, matching the static count in the assembly): 72 MFMA (the work needs 16
`v_mfma_f32_16x16x32_f16`), 1325 VALU instructions including the MFMAs, 494 LDS instructions (about 360 of them the
shim's `ds_bpermute`), 397 SALU, 20 vector memory. That is about 0.13 instructions a cycle a SIMD: latency-bound at 2
wavefronts a SIMD, not throughput-bound on any pipe.

`shim_probe`, SIMD cycles a call at 2 wavefronts a SIMD (8 in parentheses):

| piece | cycles | FLOPs |
|---|---:|---|
| `mma16816h` through the shim (f16 accumulator) | 339 (266) | 8192 a wavefront |
| `mma16816` through the shim (f32 accumulator) | 368 (283) | 8192 |
| `v_mfma_f32_16x16x16_f16` | 30 (23) | 8192 |
| `v_mfma_f32_16x16x32_f16` | 41 (35) | 16384 |
| `ldsm4` emulation | 217 (212) | |
| `ldsm4t` emulation | 427 (424) | |

`ablate1` / `ablate2` (timing only, wrong results): with `lfMfma16816` reduced to one MFMA on the fragments as they
are (no gathers, DPP or selects), the kernel takes 64% of the baseline's time at 4967 tokens (52.07 ms) and 68% at
1208 (5.875 ms); with the ldmatrix emulations' shuffles also removed, 58% and 63% (this level also lets the compiler
merge LDS reads, so it overstates the ldmatrix share). So the fragment-layout shim accounts for about a third of the
kernel's time, 0.56 s of the 1.57 s per direction at 4967 tokens, and the ldmatrix emulation for roughly another 6%.
What remains after removing both, 47 ms, is still 37 times the 1.29 ms the FLOPs take at the matrix peak. It is not
broken down here; the likely contributors (not measured separately) are the softmax's f16/f32 conversions and
shuffles, the low occupancy with spills, and the single-stage loads with a barrier pair every 32 keys. A kernel built
on gfx950's own MFMA layouts (16x16x32 f16, scores and row sums in f32 accumulators, K and V read straight into
operand layout) removes the shim and the ldmatrix emulation by construction.
