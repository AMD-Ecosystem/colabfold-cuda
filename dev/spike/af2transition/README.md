# AF2 pair transition harness (MI355X)

A standalone harness for cf-af2's pair transition kernel on AMD Instinct MI355X (gfx950), so that faster versions
can be written against one fixed definition of correctness and timing. The baseline is the kernel cf-af2 runs today,
called as `af2/src/evoformer.cuh` calls it (`transition` at 128 channels, which takes `fusedTransitionRaw<true>`).
`dev/spike/transition` is the same harness for cf-af3's SwiGLU form.

## The computation

AF2's pair transition (ReLU with biases, factor 4), applied to every row of the pair (`rows = n * n` for `n`
residues), in place:

```text
xn  = LayerNorm(x) * scale + offset            (over the C = 128 channels, eps 1e-5, biased variance)
h   = ReLU(xn W1 + b1)                          (I = 512)
x  += h W2 + b2
```

## Layouts

| tensor | shape | type |
|---|---|---|
| `x` | `[rows][C]` | f32 (cf-af2's pair on AMD GPUs); bf16 where the pair is stored so (`PAIR16`) |
| `lnScale`, `lnOffset`, `b2` | `[C]` | f32 |
| `b1` | `[I]` | f32 |
| `W1` | `[C][I]` | f16 |
| `W2` | `[I][C]` | f16 |

## The candidate interface

`transition.h`: implement

```cpp
void transitionCandidate(const TransitionArgs& args);   // asynchronous, on args.stream
const char* transitionCandidateName();
```

in one source file and build with `CANDIDATE=path/to/it.cu bash build.sh`. The file is compiled with the same flags
as cf-af2 (including `-include hip/cuda_to_hip.h` and `LF_ACC16`), so it may include `af3/src` headers. A candidate
updates `x` in place, must give the same output on every call, and must handle any row count. It may cache data
derived from the weights keyed by their addresses, as cf-af2 does; the harness never frees a weight buffer, so no
address is reused.

## Building and running

```bash
# hipcc on PATH (ROCm 7 or later, or TheRock); ARCH defaults to gfx950, OUT to this directory
CANDIDATE=path/to/candidate.cu bash dev/spike/af2transition/build.sh
./bench --n=816 --impl=candidate --pair=f32                # rows = n * n, typical random inputs
./bench --inputs=DUMP_DIR --impl=candidate --no-time       # real activations, see below
./bench --sweep --impl=candidate                           # awkward row counts and the known-answer cases
```

Options: `--rows=R` (instead of `n * n`), `--pair=bf16|f32` (default bf16 for generated inputs, a dump's own type
otherwise; with `--inputs`, `f32` stores a bf16 dump's values exactly as an f32 pair), `--scales=typical|wide`,
`--case=random|constant|zerow2|nanrows`, `--seed=S`, `--check-rows=K` (rows compared against fp64, default 2048: the
first two, the last two and others spread over the rest, or every row if there are no more than K), `--warmup=3
--iters=10 --repeats=3`, `--no-time`, `--no-baseline` (with `--no-time`: the implementation stands in for the
baseline, for GPUs where the fused kernel refuses the size).

## Correctness

Before anything is timed, `bench` runs the baseline and the chosen implementation once each, the implementation a
second time, and:

- computes the fp64 transition of the checked rows from the stored inputs (`reference.cuh`), and compares the update
  `y = out - x` of each implementation against it (relative RMS error, max abs error, cosine), and the output itself;
- compares the implementation's whole output against the baseline's, as updates (on the GPU, every row);
- requires the second run to be bitwise identical to the first;
- requires the 4096 bytes past every output buffer to be unchanged.

The bar (constants at the top of `bench.cu`), on the update of the checked rows against fp64:

- relative RMS error and max abs error no worse than the baseline's on the same inputs (the RMS also at most
  `1e-2`), but never asked to be below 3 times the storage floor (the error of storing the exact output);
- no element off by more than `5e-2` of max |y| and one unit in the last place of the stored output;
- no non-finite value anywhere, and the whole output's update within relative RMS `2e-2` of the baseline's (or twice
  the floor rule's).

The baseline accumulates the second product in f16 (cf-af2 builds with `LF_ACC16`), so its error on an f32 pair is
well above the storage floor; a candidate accumulating in f32 is held to it.

Known-answer cases (`--case=`): `zerow2` sets W2 and b2 to zero, so the output must equal the input bit for bit (it
checks the residual path and that no row outside the input is written or lost); `constant` makes every channel of a
row equal, a zero variance, so the LayerNorm's output is its offset (it checks the epsilon path); `nanrows` runs the
random typical case, then again with rows `r % 97` in {5, 50, 80} poisoned (a NaN in one channel, +Inf in channel 0,
-Inf in every channel), and requires every other row's output to be bitwise identical to the clean run's and finite.

`--sweep` runs the check (no timing) over rows in {1, 2, 3, 15, 16, 17, 31, 33, 63, 64, 65, 127, 129, 255, 256, 257,
511, 513, 1000, 3392, 3393, 4097, 65537, 300001} (not multiples of any tile; 3393 rows is where the baseline's
dispatcher changes form), the five input cases (typical and wide random, constant, zerow2, nanrows), and both pair
types.

### Real activations

`af2/src/evoformer.cuh` has a development hook on this branch: run cf-af2 with `CF_DUMP_AF2_TRANSITION=DIR` and it
logs every 128-channel transition call to stderr and writes the inputs of calls `CF_DUMP_AF2_TRANSITION_AT` and the
next (counted from 0), the first `CF_DUMP_AF2_TRANSITION_ROWS` rows (default 2^18) and the weights, then exits.
`bench --inputs=DIR/call20` reads them (`meta.txt`: `rows C I bf16|f32 rowsOfTheCall`; `x.bf16` or `x.f32`;
`ln_scale.f32`; `ln_offset.f32`; `b1.f32`; `b2.f32`; `w1.f16`; `w2.f16`).

## Timing

`hipEvent` pairs around each launch on the harness stream, after the copy that restores `x` (outside the timed span);
`--warmup` launches then `--iters` timed launches, `--repeats` rounds alternating the baseline and the candidate (which
goes first alternates too). Reported: median, p10, p90 and min, TFLOP/s counting `4 C I` FLOP a row against
MI355X's 2500 TFLOP/s dense FP16 matrix peak, and the bandwidth of reading and writing `x` once.
The inputs are the same buffers every launch and caches are not flushed between them.

## Baseline

On HIP `ccMajor()` is 7, so `fusedTransitionRaw<true>` takes the one-stage, register-staged form written for a T4
once a call has at least 3393 rows: `fusedTransitionK<128, 4, true, 1, 16, PT, 1>` (64-row blocks of 128 threads),
its m16n8k16 products and ldmatrix loads emulated on the matrix cores through `af3/src/mfma.cuh`, the second product
accumulated in f16.
