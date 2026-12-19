# Grid attention output-projection harness (MI355X)

A standalone harness for the output projection of cf-af3's triangle (grid) attention on AMD Instinct MI355X (gfx950),
so that faster versions can be written against one fixed definition of correctness and timing. The baseline is the
kernel cf-af3 runs today, called exactly as `af3/src/pairtrack.cuh` calls it on HIP: one call per chunk of grid rows
(20 a direction at 4967 tokens, 3 at 1208), two directions a pair block.

## The computation

The attention's rows are the pairs in (grid row, position) order: call row `q` is `Q = q0 + q = r * n + s`, and it
updates pair `(r, s)` in the row direction and `(s, r)` in the column direction (`tr`):

```text
pair[(r, s)] += gathered[q] Wout (+ ob)            (gathered [rows][C] f16, Wout [C][C] f16, the pair bf16 or f32)
```

`gathered` is the attention's gated output for the chunk. In the folds dumped here there is no bias `ob`.

## The candidate interface

`grid_out.h`: implement `gridOutCandidate(const GridOutArgs&)` (asynchronous, on `args.stream`) and
`gridOutCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`.

## Building and running

```bash
CANDIDATE=$PWD/dev/spike/grid_out/candidate_a.cu bash dev/spike/grid_out/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate [--tr=1] [--pair=f32]
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0 [--pair=f32]   # real activations
./bench --sweep --impl=candidate
```

Options: `--ob=0|1` (a generated bias), `--scale=S` (the attention output's spread), `--chunk=TOKENS` (default
cf-af3's `max(256, 2^19 / n)` grid rows), `--seed=S`, `--check-rows=K` (0 is all, default 65536),
`--warmup=2 --iters=5 --repeats=3`, `--no-time`.

## Correctness

`bench` checks two calls of a direction: the first and the last (a partial chunk when `n` is not a multiple of the
chunk, with NaN, Inf and -Inf in the gathered buffer's rows past the call's). For each, it runs the baseline once and
the implementation twice, each on a fresh copy of the pair followed by 4096 elements of slack, and:

- computes the fp64 update of the checked rows (`reference.cuh`, on the GPU) and compares each implementation's
  update `out - x` against it, with the storage floor (the error of storing the exact `x + u`);
- compares the whole update against the baseline's, requires the second run to be bitwise identical, the slack
  unchanged, and every pair outside the call unchanged.

The bar (constants at the top of `bench.cu`, fixed before any candidate ran):

- relative RMS error of the update no more than the baseline's on real activations (1.05 times it on generated
  inputs), never asked to be below 1.5 times the storage floor;
- no more elements off by more than `2e-2` of max |u| and one ulp of the output than the baseline has;
- the whole update within relative RMS `1e-2` (or twice the floor rule's) of the baseline's, and no non-finite value.

On a bf16 pair the storage floor is all of the update's error (relative RMS 0.13 to 0.19 on the dumps, 5.2e-3 on
generated inputs). The same inputs on an f32 pair (`--pair=f32`, the dumps widened exactly) check the arithmetic:
there is no LayerNorm in this stage, so the error is the products' f32 accumulation (relative RMS about 1e-7 on
generated inputs, 2e-6 on the dumps, where the pair is large against the update).

`--sweep` checks every row for n in {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257}, four
call forms (both directions; a bias; chunks of 3 and 7 grid rows and the default; an attention output 30 times wider)
and both pair types: 152 cases.

### Real activations

`af3/src/fusedtriangle.cuh` has a development hook on this branch: run cf-af3 with `CF_DUMP_GRIDOUT=DIR` and it logs
every `gridOut128` call and, of the calls that start a grid attention's output, writes the inputs of calls
`CF_DUMP_GRIDOUT_AT` and the next (counted from 0), restricted to the top-left `m x m` pairs (`m = min(n,
CF_DUMP_GRIDOUT_N)`, default 1024): the pair, and the gathered rows of the call's first `min(m, chunk)` grid rows.
`bench --inputs=DIR/call368` reads `meta.txt` (`m C bf16|f32 n tr gridRows callGridRows`), `pair.bf16` or
`pair.f32`, `gathered.f16`, `wout.f16` and `ob.f32` if present, and runs the dump's `m` tokens with the dump's grid
rows as the chunk.

## Timing

`hipEvent` pairs around a whole direction (every chunk's call, after the copy that restores the pair) on the harness
stream; `--warmup` directions then `--iters` timed ones, `--repeats` rounds alternating the baseline and the candidate.
Reported: median, p10, p90 and min; TFLOP/s counting `2 C^2` FLOP a row; the bandwidth of reading `gathered` and the
pair and writing the pair once.

## Baseline

`gridOutRaw<128>` takes `gridOutK<128, 128, 4, PT, 4>` on HIP (`ccMajor()` is 7 there, so the form that streams the
weight a quarter at a time through LDS), 64-row blocks of 128 threads, its m16n8k16 products and ldmatrix loads
emulated on the matrix cores through `af3/src/mfma.cuh`.

One MI355X, ROCm from TheRock 10.1.0, `bench` defaults, typical random inputs, a direction:

| tokens | pair | `--tr` | median ms | p10-p90 ms |
|---:|---|---|---:|---:|
| 1208 | bf16 | 0 | 1.438 | 1.430-1.494 |
| 1208 | bf16 | 1 | 1.442 | 1.437-1.498 |
| 4967 | bf16 | 0 | 22.76 | 22.74-22.79 |
| 4967 | bf16 | 1 | 22.88 | 22.86-22.98 |
| 4967 | f32 | 0 | 24.17 | 24.14-24.20 |

The baseline's time varies by host: on one of the MI355X hosts used it took 31.7 ms a direction at 4967 tokens
(2.05 ms at 1208), 1.4 times the table's, while the candidate kernel's time was the same there. Compare times from one
run only.
