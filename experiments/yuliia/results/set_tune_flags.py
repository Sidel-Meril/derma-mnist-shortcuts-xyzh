"""Rewrite the experiment flags of the tune stage in dvc.yaml.

Usage: python set_tune_flags.py DVC_YAML --arch resnet50 --input-size 128 \
    --class-weights none --sampler none --n-trials 10 --epochs 30 \
    [--fixed-params PATH]
"""

import argparse
import re
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("dvc_yaml", type=Path)
parser.add_argument("--arch", required=True)
parser.add_argument("--input-size", required=True)
parser.add_argument("--class-weights", required=True)
parser.add_argument("--sampler", required=True)
parser.add_argument("--n-trials", required=True)
parser.add_argument("--epochs", required=True)
parser.add_argument("--fixed-params", default=None)
args = parser.parse_args()

text = args.dvc_yaml.read_text(encoding="utf-8")
start = text.index("  tune:\n")
end = text.index("    deps:", start)
block = text[start:end]

block = re.sub(r"\n      --fixed-params [^\n]+", "", block)
for flag, value in (
    ("--arch", args.arch),
    ("--input-size", args.input_size),
    ("--class-weights", args.class_weights),
    ("--sampler", args.sampler),
    ("--n-trials", args.n_trials),
    ("--epochs", args.epochs),
):
    block, count = re.subn(rf"(\n      {flag} )[^\n]+", rf"\g<1>{value}", block)
    if count != 1:
        sys.exit(f"flag {flag} found {count} times in the tune stage")
if args.fixed_params:
    block = block.rstrip("\n") + f"\n      --fixed-params {args.fixed_params}\n"

args.dvc_yaml.write_text(text[:start] + block + text[end:], encoding="utf-8")
print(block)
