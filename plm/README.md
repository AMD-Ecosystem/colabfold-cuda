# Protein language models in CUDA

The ESM-C and ESM2 towers run inside `cf-ef2` and `cf-af3` respectively, or on their own with `cf-plm`.

| tower | file | read by | weights |
|---|---|---|---|
| **ESM-C** 600M, 300M, 6B | `esmc.cuh` | ESMFold2 (`ef2`), through its shim `ef2/src/shim.cuh`, which mixes all 37 hidden states | LocalFold's published int3 bundles (600M, 300M); 6B as resident int8 codes |
| **ESM2** 3B | `esm2.cuh` | Chai-1 (`af3 --model=chai1`), its last state onto each protein token | af3-any-model's `lm/esm2.bin.zst`, resident int8 codes (2.7 GB, not 11) |

- `esmcTower(e, ids, seq, onState)` runs ESM-C over the rows and hands every hidden state - the embedding, each
  block's, the last after the final LayerNorm - to `onState`; attention stays within a chain (`seq`). Its weights are
  the bundle entries named `c/...`; its float32 building blocks are ef2's `ops.cuh`.
- `esm2::` runs ESM2 3B one chain at a time as `[BOS, residues, EOS]` and keeps the last state, as af3-any-model's
  `alphafold3/model/esm.py` does. Its weights are the entries named `e/...`; its kernels are af3's.

Both are held to their references through the models that read them: ESM-C stage by stage in ESMFold2's oracle
checks ([dev/ef2.md](../dev/ef2.md), "Exactness"), ESM2 within 1.0e-2 of the float32 model ([dev/af3.md](../dev/af3.md),
Chai-1).

Chai-1 stays in the AlphaFold 3 family: apart from these embeddings its network is AlphaFold 3's - a pairformer
with an MSA module and templates, the atom transformer, the diffusion sampler, the confidence head - and it runs
on af3's kernels. A language model is a part a model plugs in, not a family.

## Standalone residue states

Build with `bash build.sh plm` and pass one protein chain in uppercase (standard residues or X).

```sh
./cf-plm --model=esmc-600m --sequence="$SEQ" --out=example
```

Use `esmc-300m` (960 channels), `esmc-600m` (1152), `esmc-6b` (2560) or `esm2-3b` (2560).
The file `example_embeddings.npy` contains one FP32 row per residue after final LayerNorm, excluding BOS and EOS.
Weights are af3-any-model's int8 towers, fetched into `~/.cache/localfold` or `--weights-dir=DIR`, or loaded
directly with `--bundle=DIR`. The ESM-C models are the ones ESMFold2 reads: at 300M and 600M biohub's
`ESMC-300M-1500000` and `ESMC-600M-1500000`, not the public `ESMC-300M`/`ESMC-600M`. Against the float32 models on 6MRR, the
int8 300M and 600M states are 1.6e-2 relative RMS (per-residue cosine 0.9998 or better); the 6B and ESM2 3B are not
measured. The ESMFold2-fast folds read LocalFold's int3 ESM-C bundles instead (0.38 at 600M), so their
`--save-plm-embeddings` is not `cf-plm`'s output unless `cf-plm` is given that bundle.
`--fast` (default), `--no-fp8` and `--exact` change nothing on these int8 weights, which every mode runs
as the folds do; they choose ESM-C's arithmetic only with a float `--bundle`.

## During folding

Add `--save-plm-embeddings` to a single local Chai-1 or ESMFold2 job on one GPU with the tower enabled.
The file `<prefix>_plm_embeddings.npy` contains final states in protein chain order before token mapping or layer mixing.
For multiple chains, `<prefix>_plm_offsets.npy` stores cumulative residue counts from zero through the total as FP32.
With `cf-ef2` also built, run `python plm/gate.py esmc-600m` to compare standalone and folding outputs for that model.

---

Development notes: [dev/plm.md](../dev/plm.md).
