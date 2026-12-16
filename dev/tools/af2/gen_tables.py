"""AlphaFold 2's residue tables (the structure module's) as walk lines - cpp/featurise/af2_tables.inc.

    <python with af3-any-model> dev/tools/af2/gen_tables.py <af3-any-model checkout> > cpp/featurise/af2_tables.inc

The same six tables dev/tools/af2/export_weights.py writes, from the reference's residue_constants and all_atom:
`c <name> <n> <floats>` and `I <name> <n> <ints>` walk lines, for a checkpoint that carries none (DeepMind's).
"""
import os, sys
import numpy as np
sys.path[:0] = [os.path.join(sys.argv[1], "src"), os.path.join(sys.argv[1], "dev", "oracles")]
from alphafold3.af2.common import residue_constants as rc
from alphafold3.af2.model import all_atom
tables = [("rigid_group_default_frame", rc.restype_rigid_group_default_frame),
          ("atom14_to_rigid_group", rc.restype_atom14_to_rigid_group),
          ("atom14_rigid_group_positions", rc.restype_atom14_rigid_group_positions),
          ("atom14_mask", rc.restype_atom14_mask),
          ("atom37_to_atom14", all_atom.RESTYPE_ATOM37_TO_ATOM14),
          ("atom37_mask", all_atom.RESTYPE_ATOM37_MASK)]
print("// GENERATED from af3-any-model's alphafold3/af2 residue_constants and all_atom by dev/tools/af2/gen_tables.py - do not edit.")
print("// AlphaFold 2's structure-module residue tables as walk lines (c: float32, I: int32), for a DeepMind checkpoint.")
print("inline const std::vector<std::string>& af2ResidueTableLines() {")
print("  static const std::vector<std::string> lines = {")
for name, value in tables:
    a = np.asarray(value)
    if np.issubdtype(a.dtype, np.integer):
        body = " ".join(str(int(v)) for v in a.ravel()); kind = "I"
    else:
        body = " ".join(repr(float(np.float32(v))) for v in a.astype(np.float32).ravel()); kind = "c"
    print(f'    "{kind} c/{name} {a.size} {body}",  // {tuple(a.shape)}')
print("  };")
print("  return lines;")
print("}")
