# Template stack attention harness (MI355X)

A standalone harness for the triangle attention of cf-af3's template pair stack on AMD Instinct MI355X (gfx950):
cf-af3's kernel (the baseline) and a candidate behind one interface (`tmpl_attn.h`), checked against an fp64
reference before anything is timed. It is the diffusion attention harness (`../diff_attn/README.md`) at this call's
shapes; the differences are below. With templates off cf-af3 still runs one template pass that counts, so this kernel
is in every fold: 9.3% of cf-af3's kernel time at 4967 tokens and 3.5% at 1208 (320 and 48 launches, 4 trunk passes).

## The computation

The triangle attention of `../tri_attn/README.md` at the template stack's shapes: a 64-channel pair, `heads = 4`, head
dim `D = 16` (`W = 64`), `scale = 1/sqrt(16)`, no mask, no query bias. cf-af3 (`af3/src/pairtrack.cuh`, `gridAttention`'s
generic path) launches the `n` rows of each direction in chunks of `rows = min(n, max(256, 2^19 / n))` (434 at 1208
tokens, 256 at 4967); `qkvg` is `[rows][n][4W]` with 128 positions of slack, `bias` is `[heads][n][biasStride]` with
`biasStride` = `n` rounded up to 8, `out` is `[rows][n][W]`. On HIP the call takes `flashGridHalf<16, 4, false, 64,
register-staged>`, or `flashSplitHalf` for one row of at most 192 tokens.

## Building and running

```bash
CANDIDATE=dev/spike/tmpl_attn/candidate_a.cu bash dev/spike/tmpl_attn/build.sh
./bench --n=1208 --impl=candidate
./bench --n=4967 --impl=candidate
./bench --inputs=DUMP_DIR --impl=candidate         # real activations, see below
./bench --sweep --impl=candidate
./bench --padtest --impl=candidate
```

Options as the diffusion harness's, except: `--rows=R` defaults to cf-af3's chunk for `n` (or the dump's rows),
`--heads=H` to 4, there is no query bias, and `--check-rows=K` (default 8: the first, second and last rows and evenly
spaced ones, or every row if there are at most K) sets the rows compared against fp64; the whole output is compared
with the baseline. `--force-time` times a candidate even if its check failed (for timing ablations that are wrong on
purpose).

## Correctness

The bar was fixed before any candidate ran, and is the diffusion harness's: against fp64 on the checked rows, relative
RMS error at most `4e-3` and no more than the baseline's on real activations (1.05 times it on generated inputs), never
asked below 3 times the f16 storage floor; max abs error at most `2e-2` of max |ref|; no non-finite value; within
`8e-3` relative RMS of the baseline over the whole output; the second run bitwise identical. `--sweep`: 29 token counts
from 1 to 1701 x rows {1, 2, 5, 64} x typical / wide / uniform / onekey inputs. `--padtest`: NaN, +Inf, -Inf and 65504 in
the bias padding columns and the `qkvg` slack must leave every output finite and bitwise unchanged.

### Real activations

`af3/src/pairtrack.cuh` has a development hook on this branch: `CF_DUMP_TMPL_ATTN=DIR` logs every f16 grid attention
call of head width 16 to stderr and writes the whole chunk's inputs at the calls listed in `CF_DUMP_TMPL_ATTN_AT`
(comma-separated, counted from 0), then exits after the last (`meta.txt`: `n rows heads D biasStride`; `qkvg.f16`;
`bias.f16`). With no templates a trunk pass makes 2 blocks x 2 directions x the chunks: 12 calls at 1208 tokens, 80 at
4967. The dumps measured here are the fourth pass's first block, first chunk of each direction: calls 36 and 39 at 1208
(434 rows), 240 and 260 at 4967 (256 rows), from openbind0 folds (`--recycles=3`).
