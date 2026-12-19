# Grid attention input-projection harness (MI355X)

A standalone harness for the input projection of cf-af3's triangle (grid) attention on AMD Instinct MI355X (gfx950),
so that faster versions can be written against one fixed definition of correctness and timing. The baseline is the
kernel cf-af3 runs today, called exactly as `af3/src/pairtrack.cuh` calls it on HIP. In a fold it was 3.2% of cf-af3's
kernel time at 4967 tokens and 6.9% at 1208 (8320 and 1248 launches: 20 and 3 calls a direction, two directions a
pair block).

## The computation

The attention's rows are the pairs in (grid row, position) order: row `Q = r * n + s` reads pair `(r, s)` in the row
direction and `(s, r)` in the column direction (`tr`), with `x` its 128 channels:

```text
xn       = LayerNorm(x) * lnScale + lnOffset                (eps 1e-5)
out[Q]   = xn Wq (+ qb on the gate's columns)               ([C][4C]: q, k, v, gate; f16)
bias[h][i][jj] = log2(e) * (xn Wb)[h]                       ([C][16], columns past heads zero; f16)
```

with `(i, jj) = (r, s)` when `swap == tr`, else `(s, r)`. A direction is a sequence of calls: the first covers every
row, writes the bias of all of them and `out` for the first chunk of grid rows (its window); each later call writes
`out` for one more chunk, no bias. The chunk is `max(256, 2^19 / n)` grid rows (434 at 1208 tokens, 256 at 4967), and
`out` holds one chunk (with 128 rows of slack the attention reads past the end). In the folds dumped here: 4 heads,
no gate bias, `swap` 0.

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `pair` | `[n * n][C]` | bf16 (trunk) or f32 | pair `(a, b)` at row `a * n + b` |
| `wq` | `[C][4C]` | f16 | |
| `qb` | `[C]` | f32 | or none |
| `wb` | `[C][16]` | f16 | |
| `out` | `[window rows][4C]` | f16 | nothing past the window may be written |
| `bias` | `[heads][n][stride]` | f16 | `stride` = `n` rounded up to 8; the padding columns are never written |

## The candidate interface

`grid_in.h`: implement `gridInCandidate(const GridInArgs&)` (asynchronous, on `args.stream`) and
`gridInCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is
included into `bench.cu` with cf-af3's own flags.

## Building and running

```bash
CANDIDATE=$PWD/dev/spike/grid_in/candidate_a.cu bash dev/spike/grid_in/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate --qb=0 [--tr=1]
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0    # real activations
./bench --sweep --impl=candidate
```

Options: `--pair=bf16|f32`, `--scales=typical|wide`, `--heads=H` (1 to 16, default 4), `--tr=0|1`, `--swap=0|1`,
`--qb=0|1` (default 1), `--chunk=TOKENS` (default cf-af3's), `--seed=S`, `--check-rows=K` (0 is all, default 65536),
`--warmup=2 --iters=5 --repeats=3`, `--no-time`.

`--ref=ln16` rounds the reference's LayerNorm output to f16, as the kernels do, so that the comparison sees the
projection's arithmetic (its accumulation and the output's rounding) rather than the LayerNorm's f16 rounding; each
output then also reports how many of its elements are not the reference rounded once.

## Correctness

`bench` checks two calls: the first of a direction (the bias of every row, and `out` for the window) and the last chunk
(a partial one where `n` is not a multiple of the chunk). For each, it runs the baseline once and the implementation
twice into buffers prefilled with NaN, and:

- computes an fp64 reference on the GPU (`reference.cuh`) for the checked rows from the stored inputs and compares
  `out` and the bias of each implementation against it, with the storage floor (the error of rounding the exact
  values to f16);
- compares the whole of `out` and the bias against the baseline's, requires the second run to be bitwise identical,
  and requires `out` past the window's rows and the bias's padding columns to keep their fill.

The bar (constants at the top of `bench.cu`), for `out` and the bias:

- relative RMS error against fp64 no more than the baseline's on real activations (1.05 times it on generated inputs),
  but never asked to be below 1.5 times the storage floor;
- no more elements off by more than `2e-2` of max |ref| and one unit in the last place than the baseline has (with
  one head and one token the bias is a single element, so max |ref| is that element and its own rounding error,
  identical in the baseline and the candidate, can exceed the fraction; the sweep has that case);
- within relative RMS `1e-2` of the baseline's, and no non-finite value.

`--sweep` checks every row for n in {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257}, six
call forms (row and column direction, swapped and unswapped bias, 1, 4 and 16 heads, with and without the gate bias,
chunks of 3 and 7 grid rows and the default) and both pair types: 228 cases.

### Real activations

`af3/src/fusedtriangle.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_GRIDIN=DIR` and it logs
every `gridIn128` call and, of the calls that make the bias, writes the inputs of calls `CF_DUMP_GRIDIN_AT` and the
next (counted from 0), the top-left `m x m` pairs (`m = min(n, CF_DUMP_GRIDIN_N)`, default 1024), then exits.
`bench --inputs=DIR/call368` reads `meta.txt` (`m C bf16|f32 n heads tr swap chunkTokens`), `pair.bf16` or
`pair.f32`, `ln_scale.f32`, `ln_offset.f32`, `wq.f16`, `wb.f16` and `qb.f32` if present; it runs the dump's `m`
tokens with the default chunk for `m`.

## Timing

`hipEvent` pairs around a whole direction (every call, the first through the last chunk) on the harness stream;
`--warmup` directions then `--iters` timed ones, `--repeats` rounds alternating the baseline and the candidate.
Reported: median, p10, p90 and min; TFLOP/s counting `2 C (4C + 16)` FLOP a row; and the bandwidth of reading the
pair (the first call's rows past its window are read again by their own chunk) and writing `out` and the bias once.

## Baseline

`gridInRaw<128>` launches `gridInK<128, 512, 4, PT, 64, 1>` (64-row blocks of 128 threads, the weights streamed
through LDS 64 columns a stage), its m16n8k16 products and ldmatrix loads emulated on the matrix cores through
`af3/src/mfma.cuh`.

One MI355X, ROCm from TheRock 10.1.0, `bench` defaults, typical random inputs, bf16 pair, one direction:

| tokens | calls | `--qb` | `--tr` | median ms | p10-p90 ms |
|---:|---:|---|---|---:|---:|
| 1208 | 3 | 1 | 0 | 4.485 | 4.462-4.519 |
| 1208 | 3 | 1 | 1 | 4.571 | 4.558-4.621 |
| 4967 | 20 | 0 | 0 | 74.78 | 74.68-74.87 |
| 4967 | 20 | 0 | 1 | 77.26 | 77.07-77.36 |

rocprofv3 on cf-af3 gives 1.508 ms and 3.83 ms per call at the same sizes, 4.52 and 76.7 ms a direction.

### Against the integrated kernel

`candidate_integrated.cu` adapts the harness to the kernel as integrated into cf-af3 (`af3/src/trimul_mfma.cuh` on the
port branch: `gridInRun` takes the attention's mask, declining a masked call, and the gate's bias as its C floats).
Build it in that tree with this directory copied in. `mask_decline.cu` checks the declining: with a token masked and
NaN / Inf in its pairs' rows, the masked call returns false and writes nothing, and the same call without the mask runs
and writes every output:

```bash
hipcc -x hip -O3 -std=c++17 --offload-arch=gfx950 -fgpu-default-stream=per-thread -fgpu-flush-denormals-to-zero \
  -Ihip/shim -include hip/cuda_to_hip.h dev/spike/grid_in/mask_decline.cu -o mask_decline && ./mask_decline
```
