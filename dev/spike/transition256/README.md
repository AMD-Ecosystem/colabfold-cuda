# 256-channel pair transition harness (MI355X)

A standalone harness for the widening half of cf-ef2's pair transition, the kernel `transitionUpK<256, 8>`
(`af3/src/fused256.cuh`) that cf-ef2 runs on AMD GPUs, so that a faster version can be written against one fixed
definition of correctness and timing. In an ESMFold2 fold on an MI355X it is about 28% of the kernel time at 1,208
tokens.

## The computation

For every row of the pair (`n * n` rows for `n` tokens, in chunks):

```text
xn       = LayerNorm(x) * scale + offset            (over C = 256 channels, eps 1e-5, biased variance)
a, b     = xn W1[:, 0:I], xn W1[:, I:2I]            (I = 1024)
gated    = silu(a) * b                              (f16, [rows][I])
```

cf-ef2 then multiplies `gated` by W2 in a library GEMM, adding into the pair; that GEMM is not part of this harness.

| tensor | shape | type |
|---|---|---|
| `x` | `[rows][C]` | f32 (cf-ef2's pair on AMD GPUs); bf16 also accepted |
| `lnScale`, `lnOffset` | `[C]` | f32 |
| `W1` | `[C][2I]` | f16; columns `0..I-1` the SiLU'd half, `I..2I-1` the linear half |
| `gated` | `[rows][I]` | f16 |

## The candidate interface

`transition256.h`: implement `transUpCandidate(const TransUpArgs&)` and `transUpCandidateName()` in one source file and
build with `CANDIDATE=path/to/it.cu bash build.sh` (it is compiled into `bench.cu`'s translation unit, with cf-af3's
flags, so it may include `af3/src` headers).

```bash
CANDIDATE=dev/spike/transition256/candidate_a.cu bash dev/spike/transition256/build.sh
./bench --n=1208 --impl=candidate                     # rows = n * n, f32 pair, typical random inputs
./bench --rows=524288 --impl=candidate                # one of cf-ef2's chunks
./bench --inputs=DUMP_DIR --impl=candidate --no-time  # real activations (below)
./bench --sweep --impl=candidate
```

Options: `--rows=R`, `--pair=f32|bf16`, `--scales=typical|wide`, `--case=random|constant|zerob`, `--seed=S`,
`--check-rows=K` (default 1024), `--warmup=3 --iters=10 --repeats=3`, `--no-time`, `--no-baseline` (with `--no-time`:
the implementation stands in for the baseline, for emulated targets).

## Correctness

The bar was fixed before any candidate was measured (constants at the top of `bench.cu`):

- against an fp64 reference on the checked rows (`reference.cuh`, from the stored inputs): relative RMS error at
  most `1e-2` and at most 1.5 times the baseline's on the same inputs, but never asked to be below 3 times the f16
  storage floor (the error of storing the exact result in f16); max abs error at most `5e-2` of max |ref|;
- against the baseline on every row: relative RMS difference at most twice the baseline's own error against fp64, and
  at most `2e-3`;
- every output element written (the output is filled with an f16 NaN before each launch, so an element left unwritten
  reads as non-finite), none of the 4096 elements past the output written, no non-finite value, and the repeat run
  bitwise identical.

The storage floor is small here (the output is the f16 result itself, not an update added to a large value), so the
floor rule only matters at sizes where the baseline itself is near it. The all-row comparison does not scale with
the floor.

Known-answer case: `--case=zerob` sets W1's linear half to zero, so every output must be exactly zero. `--case=constant`
makes every channel of a row equal (a zero variance: the LayerNorm gives its offset).

`--sweep` runs the check over rows in {1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513,
1000, 4097, 65537, 300001}, the four input cases (typical and wide random, constant, zerob), and both pair types.

### Real activations

`ef2/src/trunk.cuh` has a development hook on this branch: run cf-ef2 with `CF_DUMP_TRANSUP=DIR` and it logs every
256-channel transition call to stderr and writes the inputs of calls `CF_DUMP_TRANSUP_AT` and the next (the first
`CF_DUMP_TRANSUP_ROWS` rows of the pair, default 2^17, the LayerNorm and W1), then exits.

## Timing

`hipEvent` between consecutive launches on the harness stream, `--warmup` launches then `--iters` timed launches,
`--repeats` rounds alternating the baseline and the candidate. Reported: median, p10, p90, min, TFLOP/s counting
`4 C I` FLOP a row against MI355X's 2500 TFLOP/s dense FP16 matrix peak, and the bandwidth of reading `x` and writing
the output once.
