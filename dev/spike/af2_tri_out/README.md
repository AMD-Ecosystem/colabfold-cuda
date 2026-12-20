# AlphaFold 2 triangle multiplication output-stage harness (MI355X)

A standalone harness for the output stage of cf-af2's triangle multiplication on AMD Instinct MI355X (gfx950). The
baseline is the kernel cf-af2 runs on HIP, called exactly as `af2/src/evoformer.cuh` calls it in
`triangleMultiplication`'s fused 128-channel branch: `triOutRaw<__nv_bfloat16, true>` (with the output projection's
bias) on an f32 pair. It runs twice per Evoformer block (the outgoing and the incoming direction).

Adapted from cf-af3's harness (`dev/spike/tri_out` on the `perf-spike/trimul-harness` branch). What differs:

- the output projection has a bias `ob` (`TriOutArgs::ob`); the fp64 reference adds it in fp64;
- the pair is f32 only (cf-af2's; no `--pair` option);
- the dumps are cf-af2's (below), and the default size is the 816-residue monomer fold's (`--n=816`);
- `candidate_stub.cu` calls the baseline, so `--impl=candidate` works without a candidate.

## The computation

For each pair `(i, j)` of the `n x n` pair, at row `q = i * np + j` of the padded plane (`np` = `n` rounded up to 8):

```text
xn          = LayerNorm(prod[:, q]) * cnScale + cnOffset         (the centre norm, eps 1e-5)
pair[i, j] += (xn Wout + ob) * sigmoid(t2[q])                    (Wout [C][C], ob [C])
```

`prod` is the contraction's output (the batched GEMM over channels of the input stage's `a` and `b`), `t2` the input
stage's gate logits.

## Layouts

| tensor | shape | type | notes |
|---|---|---|---|
| `prod` | `[C][np * np]` | bf16 | channel-major; padding rows may hold anything |
| `t2` | `[np * np][C]` | f16 | row-major; padding rows may hold anything |
| `wout` | `[C][C]` | f16 | |
| `ob` | `[C]` | f32 | |
| `pair` | `[n * n][C]` | f32 | updated in place; nothing else may be written |

## The candidate interface

`tri_out.h`: implement `triOutCandidate(const TriOutArgs&)` (asynchronous, on `args.stream`) and
`triOutCandidateName()` in one source file and build with `CANDIDATE=/abs/path/to/it.cu bash build.sh` (also
`CANDIDATE_FLAGS`, `ARCH`, default gfx950, and `OUT`, the directory for `bench`).

## Building and running

```bash
OUT=/tmp/af2_tri_out bash dev/spike/af2_tri_out/build.sh
/tmp/af2_tri_out/bench                                   # baseline against itself, generated n = 816
/tmp/af2_tri_out/bench --impl=candidate --n=1600
/tmp/af2_tri_out/bench --inputs=DUMP/call0 --impl=candidate --check-rows=0   # real activations
/tmp/af2_tri_out/bench --sweep --impl=candidate
/tmp/af2_tri_out/bench --padtest --impl=candidate
```

Options: `--scales=typical|wide`, `--case=random|constant`, `--seed=S`, `--check-rows=K` (pairs against fp64; 0 is
all, default 65536), `--warmup=3 --iters=10 --repeats=3`, `--no-time`, `--no-baseline`, `--ref=ln16` (the reference
rounds the centre norm's output to f16, as the kernels do).

Generated inputs: product per-channel mean and spread (times 30 for `wide`), gate logits N(0, 1) (times 3 for `wide`),
`Wout` N(0, 1 / C), `ob` N(0, 0.1^2), centre norm scale 1 + 0.3 N(0, 1) and offset 0.1 N(0, 1).

## Correctness

Before anything is timed, `bench` runs the baseline once and the implementation twice, each on a fresh copy of the
pair followed by 4096 elements of slack, and compares the update `out - x` of the checked pairs with the fp64 update
`u` (`reference.cuh`, on the GPU, from the stored inputs). The bar (constants at the top of `bench.cu`):

- relative RMS error of the update no more than the baseline's on dumps (1.05 times it on generated inputs), never
  asked to be below 1.5 times the storage floor (the error of storing the exact `x + u` in f32);
- no more elements off by more than `2e-2` of max |u| and one ulp of the output than the baseline has;
- the whole update within relative RMS `1e-2` (or twice the floor rule's) of the baseline's; the second run bitwise
  identical; the slack unchanged; no non-finite value.

`--sweep` checks every pair for n in {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 255, 257,
300} and three input cases (typical and wide random, constant product rows: the centre norm's epsilon path): 63 cases.
`--padtest` puts NaN, Inf and -Inf in the padding rows of `prod` and `t2` and requires the output to be bitwise the
same as with clean padding.

### Real activations

cf-af2's dump hook (`af2DumpTriIn` / `af2DumpTriOut` in `af2/src/evoformer.cuh`, `CF_DUMP_AF2TRI=DIR`,
`CF_DUMP_AF2TRI_AT=K`) writes both stages' inputs of calls K and K + 1 to `DIR/call<k>/`. This harness reads
`meta.txt` (`n C f32 outgoing|incoming mask|nomask inplace|dst`), `prod.bf16` (`[C][n * n]`, unpadded), `t2.f16`
(`[n * n][C]`, unpadded), `cn_scale.f32`, `cn_offset.f32`, `wout.f16`, `out_bias.f32`, and the pair the stage updates:
`dst.f32` when the call writes a separate destination (`dst`), else `pair.f32`. It pads the plane to `np` itself
(padding rows zero).

## Timing

`hipEvent` pairs around each launch, after the copy that restores the pair (outside the timed span); `--warmup`
launches then `--iters` timed launches, `--repeats` rounds alternating the baseline and the candidate. Reported:
median, p10, p90 and min; TFLOP/s counting `2 C^2` FLOP a padded row; the bandwidth of reading `prod`, `t2` and the pair
and writing the pair once.

## Baseline

`triOutRaw<bf16, true>` launches `triOutPK<128, WARPS, __hip_bfloat16, true, float>` where the persistent kernel's
shared memory fits (else `triOutK`); `triOutSets`, which cf-af2 tries first, applies only on an A100.
