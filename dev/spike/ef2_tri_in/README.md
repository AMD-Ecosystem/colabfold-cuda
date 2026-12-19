# ESMFold2 triangle multiplication input-stage harness, 256 channels (MI355X)

A standalone harness for the input stage of ESMFold2's 256-channel triangle multiplication on AMD Instinct MI355X
(gfx950), so that faster versions can be written against one fixed definition of correctness and timing. It is
`dev/spike/trimul` (cf-af3's 128-channel stage) adapted to ESMFold2's form: 256 channels, an f32 pair, f16 `a`, `b`
and `t2`.

## The computation

For each pair `(i, j)` of the `n x n` pair, with `x` its 256 channels:

```text
xn     = LayerNorm(x) * lnScale + lnOffset                 (eps 1e-5)
y      = xn Wpg                                            ([C][4C]: projection | gate)
a[ch]  = y[2ch]     * sigmoid(y[2C + 2ch])     * mask(i, j)
b[ch]  = y[2ch + 1] * sigmoid(y[2C + 2ch + 1]) * mask(i, j)
t2     = xn Wg                                             ([C][C], the output stage's gate logits)
```

`a` and `b` feed the contraction (an f16 batched GEMM into an f32 product), `t2` the output stage
(`dev/spike/ef2_tri_out`). They live in a padded plane, `np = n` rounded up to 8, row `q = i * np + j`, and the plane's
padding rows of `a` and `b` must be zero (the contraction sums over them).

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `pair` | `[n * n][C]` | f32 | pair `(i, j)` at row `i * n + j` |
| `mask` | `[n * n]` | f32 | or none |
| `wpg` | `[C][4C]` | f16 | columns `2ch`, `2ch + 1`: channel `ch`'s a and b; the gates `2C` on |
| `wg` | `[C][C]` | f16 | |
| `a`, `b` | `[C][np * np]` | f16 | channel-major |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows unconstrained |

## The candidate interface

`tri_in256.h`: implement `triIn256Candidate(const TriIn256Args&)` (asynchronous, on `args.stream`) and
`triIn256CandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is
included at the end of `bench.cu` (af3/src's headers define non-inline kernels), so it may call `runBaseline`;
`candidate_stub.cu`, the default, does just that.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=$PWD/dev/spike/ef2_tri_in/candidate_a.cu bash dev/spike/ef2_tri_in/build.sh
./bench --n=1208 --impl=candidate
./bench --n=2278 --impl=candidate
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0    # real activations, every row
./bench --sweep --impl=candidate                             # awkward sizes, masks, constant rows
./bench --padtest --impl=candidate                           # NaN and Inf in masked pairs
```

Options: `--scales=typical|wide`, `--case=random|constant`, `--mask=none|ones|random`, `--seed=S`,
`--check-rows=K` (rows against fp64; 0 is all, default 65536), `--warmup=3 --iters=10 --repeats=3`, `--no-time`,
`--no-baseline` (checks only), `--ref=ln16` (the reference's LayerNorm output rounded to f16, as the kernels do, so that
the comparison sees the projection's arithmetic; each output then also reports how many of its elements are not the
reference rounded once). The harness holds three sets of outputs: at 2278 tokens 7.4 GiB each, 28 GiB in all.

## Correctness

Before anything is timed, `bench` runs the baseline once and the chosen implementation twice (outputs prefilled with
NaN, so an unwritten element shows), computes an fp64 reference on the GPU (`reference.cuh`) for the checked rows from
the stored inputs, and compares. The bar (constants at the top of `bench.cu`), for each of `a`, `b` and `t2`:

- relative RMS error against fp64 no more than the baseline's on real activations (1.05 times it on generated inputs,
  where both sit at the f16 storage floor and a different but equally valid order of the f32 sums moves the fourth
  digit), but never asked to be below 1.5 times the storage floor;
- no element off by more than `2e-2` of max |ref| and one unit in the last place;
- the whole planes within relative RMS `1e-2` of the baseline's, the second run bitwise identical, and no non-finite
  value in a real row;
- `a` and `b` exactly zero in every padding row and at masked pairs, also when the pair holds NaN or Inf there
  (`--padtest`; the baseline multiplies by the mask and so passes NaN on, which is reported and not required of it).

`--sweep` checks every row for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64, 65, 100, 127, 128,
129, 191, 255, 256, 257, 300} and four input cases (typical random, wide random with a random mask, constant rows with
a mask of ones, typical with a random mask): 108 cases. Constant rows have zero variance, so the LayerNorm gives its
offset (the epsilon path).

### Real activations

`ef2/src/trunk.cuh` has a development hook on this branch (`Tri256Dump`): run cf-ef2 with `CF_DUMP_TRI256=DIR` and it
logs every `triangle256As` call and writes the inputs of calls `CF_DUMP_TRI256_AT` and the next (an outgoing and an
incoming one) to `DIR/call<k>/`, restricted to the top-left `m x m` pairs (`m = min(L, CF_DUMP_TRI256_N)`, default
1024), with the output stage's inputs, then exits. `bench --inputs=DIR/call<k>` reads `meta.txt`
(`m 256 f32 L outgoing|incoming`), `pair.f32`, `mask.f32` if present, `ln_scale.f32`, `ln_offset.f32`, `wpg.f16` and
`wg.f16`, and takes `n = m`.

## Timing

`hipEvent` pairs around each launch on the harness stream; `--warmup` launches then `--iters` timed launches,
`--repeats` rounds alternating the baseline and the candidate. Reported: median, p10, p90 and min; TFLOP/s counting
`2 C 5C` FLOP a padded row against MI355X's 2500 TFLOP/s dense FP16 matrix peak; and the bandwidth of reading the
pair and writing `a`, `b` and `t2` once. Caches are not flushed between launches.

## Baseline

ESMFold2 on HIP takes `triangle256As<half, float>` (no bf16 MMA path there): `triIn256` picks
`triIn256Form<4, half, 1, 2>` where `fused256Big()` and `twoTiles` hold, which launches
`triIn256K<256, 4, half, 1, false, float, 2, 1, half>`: 128-row blocks of 4 warps, each warp two 16-row tiles, the
weight (`tileTriIn` at 16 columns) streamed through LDS. `bench` recomputes those two conditions on the device, prints
the form, and refuses to run where ESMFold2 would take another one. It is built with cf-ef2's flags (no denormal
flush).
