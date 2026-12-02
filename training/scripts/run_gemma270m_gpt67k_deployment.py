#!/usr/bin/env python3
"""Run compact-prompt Gemma 3 270M full QAT, W8 export and GPU evaluation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ir_training.pipeline.golden_training import sha256
from run_golden_deployment import main as deploy

SPLIT_HASHES = {
    "train.jsonl": "b5803e1c95b1349e58515b53954601fb1b7489e35d408df0a4643951eeec757b",
    "val.jsonl": "8b695e80d0343739151457a71010f50ef47f2c23a548db51c5354cdd27a8267f",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True, help="Extracted verified GPT67K dataset")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exporter-python", type=Path, required=True)
    parser.add_argument("--runtime-python", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Run on the GPU host. Defaults to a read-only plan.")
    parser.add_argument("--resume-run", action="store_true", help="Reuse verified stages after training")
    args = parser.parse_args(argv)

    input_dir = args.input_dir.expanduser()
    for name, expected in SPLIT_HASHES.items():
        path = input_dir / name
        if not path.is_file() or sha256(path) != expected:
            parser.error(f"Missing or changed GPT67K split: {path}")

    deploy_args = [
        "--model-dir", str(args.model_dir), "--input-dir", str(input_dir), "--output-dir", str(args.output_dir),
        "--exporter-python", str(args.exporter_python), "--runtime-python", str(args.runtime_python),
        "--compact-qat", "--devices", "auto", "--epochs", "1", "--learning-rate", "5e-6", "--microbatch", "1",
        "--max-seq-length", "5120", "--max-input-tokens", "5120", "--max-new-tokens", "2048",
        "--cache-length", "7168", "--eval-steps", "100", "--golden-every-steps", "100", "--variants", "w8",
        "--tensorboard-root", os.environ.get("A2UI_TENSORBOARD_ROOT") or
        f"{args.output_dir.expanduser().absolute()}_tensorboard",
    ]
    if args.execute:
        deploy_args.append("--execute")
    if args.resume_run:
        deploy_args.append("--resume-run")
    return deploy(deploy_args, required_profile="270m")


if __name__ == "__main__":
    raise SystemExit(main())
