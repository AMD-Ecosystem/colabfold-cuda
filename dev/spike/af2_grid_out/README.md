# AlphaFold 2 grid attention output-projection harness (MI355X)

A standalone harness for the output projection of cf-af2's triangle (grid) attention on AMD Instinct MI355X (gfx950).
The baseline is the kernel cf-af2 runs on HIP, called exactly as `af2/src/evoformer.cuh` (`triangleAttentionGrid`)
calls it: `gridOutRaw<128>(o, wout, ob, pair, n, 0, n * n, tr, /*tc*/ true, /*persist*/ true)`, one call for every
grid row of a direction. It is adapted from cf-af3's `dev/spike/grid_out` harness.

## The computation

The attention's rows are the pairs in (grid row, position) order: call row `q` is `Q = q0 + q = r * n + s`, and it
updates pair `(r, s)` in the row direction and `(s, r)` in the column direction (`tr`, the ending node):

```text
pair[(r, s)] += o[q] Wout + ob            (o [rows][C] f16, Wout [C][C] f16, ob [C] f32, the pair f32)
```

`C` is 128 and so is the attention's width (4 heads of 32). cf-af2 runs this kernel for the ending direction; for the
starting direction on an f32 pair it runs a hipBLASLt GEMM with a bias-and-accumulate epilogue instead. The harness
tests both directions with `gridOutRaw`.

## The candidate interface

`grid_out.h`: implement `gridOutCandidate(const GridOutArgs&)` (asynchronous, on `args.stream`) and
`gridOutCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`.
`candidate_stub.cu`, the default, calls the baseline.

## Building and running

```bash
OUT=/some/dir CANDIDATE=$PWD/my_candidate.cu bash dev/spike/af2_grid_out/build.sh   # ARCH=gfx950 by default
./bench --impl=candidate [--n=816] [--tr=0|1]
./bench --inputs=DUMP_DIR/call0 --impl=candidate --check-rows=0                    # real activations
./bench --sweep --impl=candidate
```

Options: `--ob=0|1` (a generated bias, N(0, 0.1^2); default on, as cf-af2 always passes one), `--scale=S` (the
attention output's spread), `--chunk=TOKENS` (grid rows a call; default all, cf-af2's one-pass call; a smaller chunk
tests the calls at `q0 > 0` of its chunked form), `--seed=S`, `--check-rows=K` (0 is all, default 65536),
`--warmup=2 --iters=5 --repeats=3`, `--no-time`, `--no-baseline` (with `--no-time`).

## Correctness

`bench` checks the first call and, when chunked, the last (a partial chunk, with NaN, Inf and -Inf in the `o` buffer's
rows past the call's). For each it runs the baseline once and the implementation twice, each on a fresh copy of the
pair followed by 4096 elements of slack, and compares the update `out - x` of the checked rows against an fp64
reference (`reference.cuh`, on the GPU, bias added in fp64), with the storage floor (the error of storing the exact
`x + u` in f32). The bar (constants at the top of `bench.cu`):

- relative RMS error of the update no more than the baseline's on real activations (1.05 times it on generated
  inputs), never asked to be below 1.5 times the storage floor;
- no more elements off by more than `2e-2` of max |u| and one ulp of the output than the baseline has;
- the whole update within relative RMS `1e-2` (or twice the floor rule's) of the baseline's; the second run bitwise
  identical; the slack and every pair outside the call unchanged; no non-finite value.

`--sweep` checks every row for n in {1, 2, 3, 5, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 200, 257} and
four call forms (both directions with the bias in one call; chunks of 3 and 7 grid rows, with and without the bias; an
attention output 30 times wider): 76 cases.

### Real activations

cf-af2 has a development hook (`af2/src/evoformer.cuh`, `Af2Dump`): `CF_DUMP_AF2GRID=DIR CF_DUMP_AF2GRID_AT=K` writes
the inputs of the one-pass grid attention's calls K and K + 1 to `DIR/call<k>/`. This harness reads `meta.txt`
(`n C f32 heads Wp stride ending|starting inplace|dst`; `Wp` must be 128), `o.f16` [n*n][Wp], `wout.f16` [Wp][C],
`out_bias.f32` [C], and the pair it adds into: `dst.f32` when `dst`, else `pair.f32`. `tr` is `ending`; the call is
all `n * n` rows at `q0 = 0`. `out_meta.txt` says what the fold ran (`gridOut`, or `gemm` for the starting direction);
on a `gemm` dump the harness says so and still runs `gridOutRaw` as the baseline.

## Timing

`hipEvent` pairs around a whole direction (every call, after the copy that restores the pair) on the harness stream;
`--warmup` directions then `--iters` timed ones, `--repeats` rounds alternating the baseline and the candidate.
Reported: median, p10, p90 and min; TFLOP/s counting `2 C^2` FLOP a row; the bandwidth of reading `o` and the pair
and writing the pair once. `--n=1600` needs about 5.5 GiB.

## Baseline on HIP

`tc` and `persist` select nothing on HIP with an f32 pair: the tcgen05 form is a stub there, `gridOutPersist` tries
`gridOutSets` (A100 only: `ccOf()` is 70 under HIP) and declines an f32 pair. With `ccMajor()` 7 and `GO_QUARTERS`,
`gridOutRaw` takes the form that streams the weight a quarter at a time (`gridOutAt<4, 4, 128>`, 64-row blocks) once
there are enough blocks, as in the cf-af3 harness.

## What differs from cf-af3's harness

f32 pair only (no `--pair`); default `n` 816 (the real fold) and one call a direction (cf-af3 chunks its grid rows);
the bias on by default; cf-af2's dump format; `persist` true as cf-af2 passes it; the stub candidate calls the
baseline.
