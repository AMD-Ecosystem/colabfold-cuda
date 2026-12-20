# cf-af2 grid attention input-projection harness (MI355X)

A standalone harness for the input projection of cf-af2's triangle (grid) attention on AMD Instinct MI355X (gfx950),
so that faster versions can be written against one fixed definition of correctness and timing. The baseline is
`gridInRaw<128>` called as `af2/src/evoformer.cuh` (`triangleAttentionGrid`, its one-pass form) calls it on HIP. It is
adapted from the cf-af3 harness `dev/spike/grid_in` on `perf-spike/trimul-harness`; the differences are listed at the
end.

## The computation

The attention's rows are the pairs in (grid row, position) order: row `Q = r * n + s` reads pair `(r, s)` in the
starting direction and `(s, r)` in the ending one (`tr`), with `x` its 128 channels:

```text
xn       = LayerNorm(x) * lnScale + lnOffset                (eps 1e-5)
out[Q]   = xn Wq + qb[3C ..] on the gate's columns          ([C][4C]: q, k, v, gate; f16)
bias[h][i][jj] = log2(e) * (xn Wb)[h]                       ([C][16], columns past heads zero; f16)
```

with `(i, jj) = (r, s)` when `swap == tr`, else `(s, r)`. cf-af2 makes one call a direction: `q0` 0, every row
(`n * n`), the pair bias on, `swap == tr`, 4 heads of 32 (monomer and multimer models alike). `--chunk=K` keeps the
cf-af3 harness's chunked form (a first call with the bias and a window of `K` grid rows, then chunks without the bias).

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `pair` | `[n * n][C]` | f32 | pair `(a, b)` at row `a * n + b` |
| `wq` | `[C][4C]` | f16 | |
| `qb` | `[4C]` | f32 | or none; zero on q, k, v (cf-af2's `packGateBiasK`), the gate's bias on `3C .. 4C` |
| `wb` | `[C][16]` | f16 | columns past `heads` zero |
| `out` | `[window rows][4C]` | f16 | nothing past the window may be written (128 rows of slack allocated) |
| `bias` | `[heads][n][stride]` | f16 | `stride` = `n` rounded up to 8 (a dump's own); padding columns never written |

## Building and running

`grid_in.h`: implement `gridInCandidate(const GridInArgs&)` (asynchronous, on `args.stream`) and
`gridInCandidateName()` in one source file; it is included into `bench.cu`'s translation unit.

```bash
CANDIDATE=/abs/path/candidate.cu [ARCH=gfx950] [OUT=dir] bash dev/spike/af2_grid_in/build.sh
./bench                                   # baseline self-check and timing, generated inputs, n 816, tr 0
./bench --tr=1 --impl=candidate
./bench --inputs=DUMP_DIR/call0 --impl=candidate --check-rows=0
./bench --sweep --impl=candidate
```

Options: `--n=N` (default 816; 1600 fits an MI355X), `--scales=typical|wide`, `--heads=H` (1 to 16, default 4),
`--tr=0|1`, `--swap=0|1` (default 1: `swap == tr`), `--qb=0|1` (default 1), `--chunk=TOKENS` (default every row),
`--seed=S`, `--check-rows=K` (0 is all, default 65536), `--warmup=2 --iters=5 --repeats=3`, `--no-time`,
`--no-baseline`, `--ref=ln16` (the reference's LayerNorm output rounded to f16, as the kernels do; each output then
also reports how many of its elements are not the reference rounded once).

Generated inputs are the cf-af3 harness's (the af2_tri_in harness's pair and deviates); the gate's bias is
`0.5 N(0, 1)` on `3C .. 4C`, zero on q, k and v.

## Correctness

For the first call (and, with `--chunk`, the last chunk) `bench` runs the baseline once and the implementation twice
into buffers prefilled with NaN, computes an fp64 reference on the GPU for the checked rows (`reference.cuh`), and
requires, for `out` and the bias (constants at the top of `bench.cu`):

- relative RMS error against fp64 at most the baseline's on dumps (1.05 times it on generated inputs), never asked to
  be below 1.5 times the f16 storage floor;
- no more elements off by more than `2e-2` of max |ref| and one ulp than the baseline has;
- within relative RMS `1e-2` of the baseline's output; the repeat run bitwise identical; no non-finite value; `out`
  past the window and the bias's padding columns untouched.

`--sweep` checks every row for n in {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257, 300}
and six call forms: cf-af2's call in both directions, then `swap != tr`, no gate bias with 16 heads, and chunked
directions (later calls without the pair bias) with 4 and 1 heads: 120 cases.

### Real activations

Run cf-af2 with `CF_DUMP_AF2GRID=DIR CF_DUMP_AF2GRID_AT=K` (the hook in `af2/src/evoformer.cuh`, `af2DumpGridIn`):
it writes `DIR/callK/` and `DIR/call<K+1>/`. `bench --inputs=DIR/callK` reads `meta.txt`
(`n C f32 heads Wp stride ending|starting inplace|dst`), `pair.f32`, `ln_scale.f32`, `ln_offset.f32`, `wq.f16`,
`qb.f32`, `wb.f16`; it refuses `Wp` other than 128 and a `qb` non-zero on q, k or v, takes `tr` from
`ending`, `swap == tr` and the dump's `stride`, and runs cf-af2's whole-rows call. The output stage's files and
`dst.f32` are not read.

## Timing

`hipEvent` pairs around a whole direction on the harness stream; `--warmup` directions then `--iters` timed ones,
`--repeats` rounds alternating the baseline and the candidate. Reported: median, p10, p90 and min; TFLOP/s counting
`2 C (4C + 16)` FLOP a row; and the bandwidth of reading the pair and writing `out` and the bias once.

## Baseline

On HIP `ccOf()` reports 70, so `gridInRaw` declines the B200 and wide forms (cf-af2 passes `wide = ccMajor() == 12`)
and takes its T4 form, `gridInAt<4, 32, 128, 2>` (4 warps, two 16-row tiles a warp, 32-column weight stages), wherever
the call has at least `MIN_BLOCKS` (54) blocks of 128 rows, i.e. from n = 83; smaller calls take the 64-column
`gridInAt` forms. cf-af2 tries `f8p::gridIn8` and `gridInSets` first: both decline on HIP (no FP8 attention, not an
A100), so the harness calls `gridInRaw` alone.

## Differences from the cf-af3 harness

- The baseline call: `qb` is the full `[4C]` bias pointer, passed straight through (cf-af3's `gridIn128` passes the
  gate's `[C]` bias as `qb - 3C`); the interface's `qb` is `[4C]` too.
- f32 pair only (no `--pair`); default n 816, one call a direction (no default chunking), `swap == tr` by default.
- The dump format is the cf-af2 hook's; the sweep drops the bf16 pair and adds n 300.
- `candidate_integrated.cu` and `mask_decline.cu` are not carried over.
