#!/usr/bin/env python3
"""
gen_core_vectors.py -- whole-image vectors for sim/tb_vit_core.vhd.

Runs the bit-exact golden model over real CIFAR-10 test images and writes what
the RTL needs to be checked against: the patchified int8 input in the exact
feature-major word order vit_core consumes, and the class the reference
predicts.

The intermediate tensors are dumped too. A whole-image test that only checks
the final class tells you the design is wrong but not where; with the
intermediates on disk, a mismatch can be traced to the stage that produced it
by reading the corresponding activation region out of the simulation.

Output (sim/vectors/):
    core_input.txt     N blocks of PATCH_DIM lines, PE_ROWS values per line
    core_expect.txt    N lines: image index, true label, predicted class
    core_trace.txt     the golden model's intermediates, per image
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cifar_data import load_test
from golden_model import GoldenModel, Weights
from model_config import CONFIG

CFG = CONFIG

# Stage tensors worth dumping, in the order the accelerator produces them.
TRACE_KEYS = ("tokens", "q", "k", "v", "scores", "probs", "ctx", "attn_out",
              "y1", "fc1", "gelu", "fc2", "y2", "gap", "logits")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--weights", type=Path,
                    default=Path(__file__).resolve().parents[1] / "weights_int8")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "sim" / "vectors")
    args = ap.parse_args()

    images, labels = load_test()
    images, labels = images[:args.images], labels[:args.images]
    model = GoldenModel(Weights.load(args.weights))

    args.out.mkdir(parents=True, exist_ok=True)
    in_lines, exp_lines, tr_lines = [], [], []

    correct = 0
    for n, (img, lab) in enumerate(zip(images, labels)):
        pred, tr = model.predict(img, trace=True)
        correct += int(pred == lab)

        # Feature-major words: word k carries feature k of every token, which
        # is patches transposed.
        patches = tr["patches"]                      # (seq_len, patch_dim)
        in_lines.append(f"IMAGE {n}")
        for k in range(CFG.patch_dim):
            in_lines.append(" ".join(f"{int(v):5d}" for v in patches[:, k]))

        exp_lines.append(f"{n} {int(lab)} {int(pred)}")

        tr_lines.append(f"IMAGE {n} pred {int(pred)} label {int(lab)}")
        for key in TRACE_KEYS:
            a = np.atleast_2d(tr[key])
            tr_lines.append(f"  {key} shape {a.shape[0]}x{a.shape[1]}")
            for r in range(a.shape[0]):
                tr_lines.append("    " + " ".join(f"{int(v):5d}" for v in a[r]))

    (args.out / "core_input.txt").write_text("\n".join(in_lines) + "\n")
    (args.out / "core_expect.txt").write_text("\n".join(exp_lines) + "\n")
    (args.out / "core_trace.txt").write_text("\n".join(tr_lines) + "\n")

    preds = [int(l.split()[2]) for l in exp_lines]
    print(f"{len(images)} images, {CFG.patch_dim} words each")
    print(f"golden model predicts classes {sorted(set(preds))}")
    print(f"accuracy on this sample: {correct}/{len(images)}")
    print(f"wrote core_input.txt, core_expect.txt, core_trace.txt to {args.out}")


if __name__ == "__main__":
    main()
