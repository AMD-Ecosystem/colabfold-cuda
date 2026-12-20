# Pair-logit projection harness (MI355X)

A standalone harness for the projection of the pair to per-head logits in cf-af3's single track (the pair-biased
attention over the single representation) on AMD Instinct MI355X (gfx950), so that faster versions can be written
against one fixed definition of correctness and timing. The baseline is the kernel cf-af3 runs today, called as
`af3/src/trunk.cuh` (`singleTrack`) calls it: `lnHeads128<16>` -> `lnHeadsRaw` -> `lnHeadsK<128, 16, 8, PT>`. In a
fold it is 192 launches (48 pair blocks, 4 passes) of 6.93 ms each at 4967 tokens and 0.44 ms at 1208.

## The computation

For every pair row `r` of `x` (`rows = n * n`, the pair's 128 channels):

```text
xn        = LayerNorm(x[r]) * lnScale + lnOffset          (eps 1e-5)
out[h][r] = (xn W)[h] + rowBias[r]                        (W [128][16] f16; rowBias optional)
```

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `x` | `[rows][128]` | bf16 (the trunk's pair) or f32 | |
| `lnScale`, `lnOffset` | `[128]` | f32 | |
| `w` | `[128][16]` | f16 | |
| `rowBias` | `[rows]` | f32 | or none |
| `out` | `[16][rows]` | f32 | head-major; nothing past it may be written |

## The candidate interface

`ln_heads.h`: implement `bool lnHeadsCandidate(const LnHeadsArgs&)` (asynchronous, on `args.stream`; false declines
the call and writes nothing) and `lnHeadsCandidateName()` in one source file and build with
`CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is included into `bench.cu` with cf-af3's own flags.
`candidate_integrated.cu` adapts a tree that has `af3/src/lnheads_mfma.cuh`.

## Building and running

```bash
CANDIDATE=$PWD/dev/spike/ln_heads/candidate_integrated.cu bash dev/spike/ln_heads/build.sh
./dev/spike/ln_heads/bench --n=4967 --impl=candidate
./dev/spike/ln_heads/bench --inputs=DUMP_DIR --impl=candidate    # real activations
./dev/spike/ln_heads/bench --sweep --impl=candidate
```

Options: `--rows=R` (instead of `n * n`), `--pair=bf16|f32`, `--case=normal|wide|constant`, `--scale=S`,
`--row-bias=0|1` (default 1), `--seed=S`, `--warmup=3 --iters=10 --repeats=3`, `--no-time`.

Generated rows: `normal` is a per-row mean of 3 scale N(0, 1) plus N(0, 1) scale times a per-channel spread (so the
LayerNorm's mean subtraction cancels); `wide` makes every 13th channel 30 times larger; `constant` makes every channel
of a row equal (zero variance, so the output is the offset's projection). The 64 rows past the call's are NaN, Inf
and -Inf in every case.

## Correctness

For each problem the harness runs the baseline once and the implementation twice into buffers prefilled with a
sentinel, and computes an fp64 reference of every output on the GPU (`reference.cuh`): the LayerNorm exactly, and
also with its output rounded to f16 as the kernels store it (`ln16`), which separates the projection's own arithmetic
from the f16 storage both kernels share. The bar (constants at the top of `bench.cu`):

- relative RMS error against fp64 no more than the baseline's on real activations (1.05 times it on generated
  inputs), never asked to be below 1e-5;
- the largest error no more than 1.5 times the baseline's;
- within relative RMS 1e-2 of the baseline; the second run bitwise identical; no non-finite value; nothing past the
  output written.

`--sweep` checks 24 row counts from 1 to 1208^2 + 7, bf16 and f32 rows, the three cases, with and without the row
bias: 288 cases.

The relative RMS error of both kernels is dominated by the f16 rounding of the LayerNorm's output (about 1e-4 against
2e-6 to 4e-6 for the arithmetic, measured against the `ln16` reference), so on real activations two correct kernels
compare within a few parts per million, in either direction, depending on which f16 values round differently.

### Real activations

`af3/src/fusedtriangle.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_LNHEADS=DIR` and it logs
every `lnHeads128` call and writes the inputs of call `CF_DUMP_LNHEADS_AT` and the next (counted from 0) to
`DIR/call<k>`, the first `CF_DUMP_LNHEADS_ROWS` rows (default all). `bench --inputs=DIR/call140` reads `meta.txt`
(`rows C N bf16|f32 callRows rowBias`), `x.bf16` or `x.f32`, `scale.f32`, `offset.f32`, `w.f16` and `rowbias.f32` if
present.

## Timing

`hipEvent` pairs around each call on the harness stream; `--warmup` calls then `--iters` timed ones, `--repeats`
rounds alternating the baseline and the candidate. Reported: median, p10, p90 and min, and the bandwidth of reading
the rows and the row bias and writing the output once.

## Baseline

One MI355X, ROCm from TheRock 10.1.0, generated `normal` rows with the row bias:

| rows | pair | median ms | GB/s |
|---:|---|---:|---:|
| 1208^2 | bf16 | 0.433 | 1092 |
| 4967^2 | bf16 | 6.941 | 1152 |
| 4967^2 | f32 | 3.991 | 3585 |

rocprofv3 on cf-af3 gives 0.442 and 6.926 ms per call at 1208 and 4967 tokens.
