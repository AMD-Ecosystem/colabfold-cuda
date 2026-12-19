# ESMFold2 triangle multiplication output-stage harness, 256 channels (MI355X)

A standalone harness for the output stage of ESMFold2's 256-channel triangle multiplication on AMD Instinct MI355X
(gfx950), so that faster versions can be written against one fixed definition of correctness and timing. It is
`dev/spike/tri_out` (cf-af3's 128-channel stage) adapted to ESMFold2's form: 256 channels, an f32 product and an f32
pair.

## The computation

For each pair `(i, j)` of the `n x n` pair, at row `q = i * np + j` of the padded plane (`np` = `n` rounded up to 8):

```text
xn          = LayerNorm(prod[:, q]) * cnScale + cnOffset         (the centre norm, eps 1e-5)
pair[i, j] += (xn Wout) * sigmoid(t2[q])                         (Wout [C][C])
```

`prod` is the contraction's output (an f16 batched GEMM over channels of the input stage's `a` and `b`, into f32),
`t2` the input stage's gate logits (`dev/spike/ef2_tri_in`).

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `prod` | `[C][np * np]` | f32 | channel-major; padding rows may hold anything |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows may hold anything |
| `wout` | `[C][C]` | f16 | |
| `pair` | `[n * n][C]` | f32 | updated in place; nothing else may be written |

## The candidate interface

`tri_out256.h`: implement `triOut256Candidate(const TriOut256Args&)` (asynchronous, on `args.stream`) and
`triOut256CandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh`. The file is
included at the end of `bench.cu`, so it may call `runBaseline`; `candidate_stub.cu`, the default, does just that.

## Building and running

```bash
CANDIDATE=$PWD/dev/spike/ef2_tri_out/candidate_a.cu bash dev/spike/ef2_tri_out/build.sh
./bench --n=1208 --impl=candidate
./bench --n=2278 --impl=candidate
./bench --inputs=DUMP_DIR --impl=candidate --check-rows=0    # real activations
./bench --sweep --impl=candidate
./bench --padtest --impl=candidate
```

Options: `--scales=typical|wide`, `--case=random|constant`, `--seed=S`, `--check-rows=K` (pairs against fp64; 0 is
all, default 65536), `--warmup=3 --iters=10 --repeats=3`, `--no-time`, `--no-baseline`, `--ref=ln16` (as in
`ef2_tri_in`). At 2278 tokens the harness holds four copies of the pair (5.0 GiB each) and the planes, 27 GiB in all.

## Correctness

Before anything is timed, `bench` runs the baseline once and the implementation twice, each on a fresh copy of the
pair followed by 4096 elements of slack, computes the fp64 update `u` of the checked pairs (`reference.cuh`, on the
GPU) from the stored inputs, and compares each implementation's update `out - x` against it, with the storage floor
(the error of storing the exact `x + u` in f32). The bar (constants at the top of `bench.cu`):

- relative RMS error of the update no more than the baseline's on real activations (1.05 times it on generated
  inputs), never asked to be below 1.5 times the storage floor;
- no more elements off by more than `2e-2` of max |u| and one unit in the last place of the output than the baseline
  has;
- the whole update within relative RMS `1e-2` of the baseline's, the second run bitwise identical, the slack
  unchanged, and no non-finite value.

`--sweep` checks every pair for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 23, 31, 33, 47, 63, 64, 65, 100, 127, 129, 191,
255, 257, 300} and three input cases (typical and wide random, constant product rows: the centre norm's epsilon path):
72 cases. `--padtest` puts NaN, Inf and -Inf in the padding rows of `prod` and `t2` and requires the output to be
bitwise the same as with clean padding.

### Real activations

The dumps of `ef2_tri_in` (`CF_DUMP_TRI256`, `ef2/src/trunk.cuh`) hold the output stage's inputs of the same calls:
`prod.f32` (`[C][m * m]`), `t2.f16` (`[m * m][C]`), `cn_scale.f32`, `cn_offset.f32` and `wout.f16`, with the pair
before the update (`pair.f32`). `bench --inputs=DIR/call<k>` reads them, takes `n = m` and pads the planes to `np`.

## Timing

`hipEvent` pairs around each launch, after the copy that restores the pair (outside the timed span); `--warmup`
launches then `--iters` timed launches, `--repeats` rounds alternating the baseline and the candidate. Reported:
median, p10, p90 and min; TFLOP/s counting `2 C^2` FLOP a real pair; the bandwidth of reading `prod`, `t2` and the
pair and writing the pair once, over the real pairs.

## Baseline

ESMFold2 on HIP calls `triangleOut<4>` with an f32 product, which skips its bf16-product small-pair form and runs
`triangleOutRun<256, 4, float, half, 16>`: the non-VEC `triangleOutK<256, 4, bf16 tile, 16, float, false, float, 3,
half>` over the `n * n` rows (64-row blocks of 4 warps, `Wout` tiled 16 columns a stage by `triangleOutTiles`, cached
by its address). It is built with cf-ef2's flags (no denormal flush).
