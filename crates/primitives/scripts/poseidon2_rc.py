#!/usr/bin/env python3
"""Round constants and known answers for Ziren's KoalaBear width-16 Poseidon2.

The constants come from Plonky3's own generator (poseidon2/generate_constants.py:
the Grain LFSR of the Poseidon paper, Appendix E, seeded with field=GF(p),
S-box x^3, n=31, t=16, R_F, R_P), run here with R_F = 8 and R_P = ROUNDS_P.
Before it writes anything it checks that the same generator, run with Plonky3's
default (8, 20), reproduces Plonky3's literal KoalaBear width-16 constants and
its embedded permutation test vector, so the procedure is the standard one and
only the partial-round count differs.

    python3 poseidon2_rc.py <Plonky3 checkout> <out dir>

writes, under <out dir>: rc.json (the table and known answers), rc_rust.txt
(the `RC_16_38_U32` rows), rc_go.txt (`init_rc16`) and rc_cpp.txt (the rows of
the C++ header).

Table layout (what every Ziren implementation indexes): 4 + ROUNDS_P + 4 rows of
16; rows 0..4 are the initial full rounds, row 4 + r holds partial round r's
constant in element 0 (the other 15 are zero and unused), and the last 4 rows
are the final full rounds.
"""
import importlib.util
import json
import os
import re
import sys

ROUNDS_F = 8
ROUNDS_P = 30
T = 16

plonky3, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("gc", os.path.join(plonky3, "poseidon2", "generate_constants.py"))
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)

P = gc.FIELDS["koalabear"]["prime"]
N = P.bit_length()
ALPHA = gc.compute_alpha(P)
assert (P, N, ALPHA) == (0x7F000001, 31, 3)


def consts(r_f, r_p):
    return gc.generate_round_constants_poseidon2(gc.GrainLFSR(N, T, r_f, r_p), P, N, T, r_f, r_p)


# 1. The generator is Plonky3's: (8, 20) gives Plonky3's literal constants.
assert gc.compute_round_numbers(P, T, ALPHA, 128) == (8, 20)
src = open(os.path.join(plonky3, "koala-bear", "src", "poseidon2.rs")).read()


def literal(name):
    m = re.search(r"pub const " + name + r"\b[^=]*=\s*KoalaBear::new_(?:2d_)?array\(\[(.*?)\]\);", src, re.S)
    return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]


ei, it, ef = consts(8, 20)
assert sum(ei, []) == literal("KOALABEAR_POSEIDON2_RC_16_EXTERNAL_INITIAL")
assert it == literal("KOALABEAR_POSEIDON2_RC_16_INTERNAL")
assert sum(ef, []) == literal("KOALABEAR_POSEIDON2_RC_16_EXTERNAL_FINAL")
assert gc.check_embedded_test_vector("koalabear", T)

# 2. The same procedure with R_P = ROUNDS_P.
ei, it, ef = consts(ROUNDS_F, ROUNDS_P)
rows = ei + [[c] + [0] * (T - 1) for c in it] + ef
assert len(rows) == ROUNDS_F + ROUNDS_P and all(len(r) == T and all(0 <= x < P for x in r) for r in rows)

ME = gc.generate_external_matrix(T, P)
DIAG = gc.default_internal_diagonal("koalabear", T, P)


def perm(state):
    return gc.poseidon2_permutation(state, ME, DIAG, ei, it, ef, ALPHA, P, T)


inputs = [list(range(T)), [0] * T, [P - 1 - i for i in range(T)]]
kat = [{"input": x, "output": perm(x)} for x in inputs]

os.makedirs(out, exist_ok=True)
json.dump({"p": P, "rounds_f": ROUNDS_F, "rounds_p": ROUNDS_P, "rows": rows, "kat": kat}, open(os.path.join(out, "rc.json"), "w"), indent=1)
with open(os.path.join(out, "rc_rust.txt"), "w") as f:
    for r in rows:
        f.write("    [" + ", ".join("0x%08x" % x for x in r) + "],\n")
with open(os.path.join(out, "rc_go.txt"), "w") as f:
    f.write("func init_rc16() {\n\tround := 0\n\n")
    for r in rows:
        f.write("\trc16[round] = [KOALABEAR_WIDTH]koalabear.Variable{\n")
        for x in r:
            f.write('\t\tkoalabear.NewFConst("%d"),\n' % x)
        f.write("\t}\n\tround += 1\n\n")
    f.write("}\n")
with open(os.path.join(out, "rc_cpp.txt"), "w") as f:
    for r in rows:
        f.write("    {\n" + "".join("        %dU,\n" % x for x in r) + "    },\n")
print("ok: generator reproduces Plonky3 (8, 20); wrote (%d, %d), %d rows" % (ROUNDS_F, ROUNDS_P, len(rows)))
for k in kat:
    print("kat", k["input"][:3], "->", k["output"][:4])
