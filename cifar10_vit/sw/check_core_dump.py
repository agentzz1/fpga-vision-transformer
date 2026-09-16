#!/usr/bin/env python3
"""
check_core_dump.py -- find the first stage where the RTL leaves the reference.

Compares sim/vectors/core_dump.txt (written by sim/tb_vit_dump.vhd after
running image 0) against the golden model's intermediate tensors, applying the
layout each region is stored in. Prints the first mismatching stage, which is
the one to debug; everything after it is downstream noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cifar_data import load_test
from golden_model import GoldenModel, Weights
from model_config import CONFIG

CFG = CONFIG
VEC = Path(__file__).resolve().parents[1] / "sim" / "vectors"

# (region index, trace key, layout) in the order tb_vit_dump emits them.
#   "fm"  feature-major: word[k] lane t = tensor[t][k]
#   "tm"  token-major:   word[t*stride + g] = tensor[t][g*16 : (g+1)*16]
#   "l0"  lane 0 only:   word[k] lane 0 = vector[k]
REGIONS = [
    (0,  "tokens",   "fm"),
    (1,  "q",        "fm"),
    (2,  "k",        "fm"),
    (3,  "v",        "tm"),
    (4,  "scores",   "tm"),
    (5,  "probs",    "fm"),
    (6,  "ctx",      "fm"),
    (7,  "attn_out", "fm"),
    (8,  "y1",       "fm"),
    (9,  "gelu",     "fm"),
    (10, "fc2",      "fm"),
    (11, "y2",       "fm"),
    (12, "gap",      "l0"),
    (13, "logits",   "l0"),
]


def read_dump() -> dict[int, np.ndarray]:
    out, cur, rows = {}, None, []
    for line in (VEC / "core_dump.txt").read_text().splitlines():
        if line.startswith("REGION"):
            if cur is not None:
                out[cur] = np.array(rows, dtype=np.int32)
            cur, rows = int(line.split()[1]), []
        elif line.strip():
            rows.append([int(x) for x in line.split()])
    if cur is not None:
        out[cur] = np.array(rows, dtype=np.int32)
    return out


def expected_words(tensor: np.ndarray, layout: str) -> np.ndarray:
    """Rearrange a golden-model tensor into the words the RTL should hold."""
    r = CFG.pe_rows
    if layout == "fm":
        return tensor.T                              # (features, tokens)
    if layout == "tm":
        t, d = tensor.shape
        return tensor.reshape(t, d // r, r).reshape(t * (d // r), r)
    # lane 0 only: the rest of the word is padding
    w = np.zeros((len(tensor), r), dtype=np.int32)
    w[:, 0] = tensor
    return w


def main() -> None:
    images, _ = load_test()
    model = GoldenModel(Weights.load(Path(__file__).resolve().parents[1] /
                                     "weights_int8"))
    _, tr = model.predict(images[0], trace=True)
    dump = read_dump()

    first_bad = None
    for idx, key, layout in REGIONS:
        got = dump.get(idx)
        if got is None:
            print(f"{key:<10} MISSING from dump")
            continue
        tensor = tr[key].reshape(-1) if layout == "l0" else np.atleast_2d(tr[key])
        want = expected_words(tensor, layout)

        n = min(len(want), len(got))
        # Lane-0 regions carry padding in the other lanes; only lane 0 is real.
        if layout == "l0":
            same = np.array_equal(want[:n, 0], got[:n, 0])
            bad = int((want[:n, 0] != got[:n, 0]).sum())
            total = n
        else:
            same = np.array_equal(want[:n], got[:n])
            bad = int((want[:n] != got[:n]).sum())
            total = want[:n].size

        mark = "ok " if same else "BAD"
        print(f"{mark} {key:<10} words {len(got):>4}  mismatched {bad}/{total}")
        if not same and first_bad is None:
            first_bad = (key, want[:n], got[:n], layout)

    if first_bad is None:
        print("\nevery region matches the golden model")
        return

    key, want, got, layout = first_bad
    print(f"\nfirst divergence: {key}")
    lanes = 1 if layout == "l0" else CFG.pe_rows
    shown = 0
    for w in range(len(want)):
        for m in range(lanes):
            if want[w][m] != got[w][m]:
                print(f"  word {w:>3} lane {m:>2}: expected {want[w][m]:>5}"
                      f"  got {got[w][m]:>5}")
                shown += 1
                if shown >= 12:
                    return


if __name__ == "__main__":
    main()
