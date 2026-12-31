#!/usr/bin/env python3
"""Preview or execute final-config supervised training without changing the driver."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

from release_utils import ROOT, SEEDS, training_defaults

FIXED_CONFIG = {
    "sampler": "domain_stratified_fixed",
    "loss": "binary_cross_entropy",
    "selection_metric": "balanced_domain_mcc",
}


def parameter_arguments(config: dict, root: Path = ROOT) -> list[str]:
    defaults = training_defaults(root)
    allowed = set(json.loads((root / "model/config.json").read_text(encoding="utf-8")))
    if set(config) != allowed:
        raise ValueError(
            f"Final config fields differ: missing={sorted(allowed - config.keys())}, "
            f"unknown={sorted(config.keys() - allowed)}"
        )
    arguments = []
    for name, value in config.items():
        if name in FIXED_CONFIG:
            if value != FIXED_CONFIG[name]:
                raise ValueError(f"{name} is fixed by train.py to {FIXED_CONFIG[name]!r}")
            continue
        if name not in defaults:
            raise ValueError(f"No supported training CLI option for {name}")
        if (
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
        if isinstance(defaults[name], int) and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if name == "num_workers":
            valid = value >= 0
        elif name == "dropout":
            valid = 0 <= value < 1
        elif name == "ncaa_batch_fraction":
            valid = 0 < value < 1
        else:
            valid = value > 0
        if not valid:
            raise ValueError(f"Invalid value for {name}: {value}")
        arguments.extend((f"--{name}", str(value)))
    return arguments


def make_commands(args: argparse.Namespace, root: Path = ROOT) -> list[list[str]]:
    seeds = args.seeds
    if (
        not seeds or len(set(seeds)) != len(seeds)
        or any(seed < 0 for seed in seeds)
    ):
        raise ValueError("Seeds must be distinct nonnegative integers")
    config_path = root / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    parameters = parameter_arguments(config, root)
    output = (root / args.output_dir).resolve()
    frozen = (root / "model/checkpoints").resolve()
    if output == frozen or output.is_relative_to(frozen):
        raise ValueError("Training output must not be inside frozen model/checkpoints")
    features = root / args.feature_dir
    chemical_features = root / (getattr(args, "chemical_feature_dir", None) or args.feature_dir)
    representation = getattr(args, "chemical_representation", "coconut")
    if representation != "coconut" and not getattr(args, "chemical_feature_dir", None):
        raise ValueError("Control training requires an explicit --chemical-feature-dir")
    commands = []
    for seed in seeds:
        target = output / f"seed_{seed}"
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise ValueError(f"Refusing nonempty or non-directory seed output: {target}")
        command = [
            args.python, "model/train.py",
            "--train_csv", str(args.train_csv),
            "--val_csv", str(args.val_csv),
            "--test_csv", str(args.test_csv),
            "--esm_feature_dir", str(args.feature_dir),
            "--dmpnn_feature_dir", str(getattr(args, "chemical_feature_dir", None) or args.feature_dir),
            "--output_dir", str(Path(args.output_dir) / f"seed_{seed}"),
            "--seed", str(seed), *parameters,
        ]
        if getattr(args, "use_amp", False):
            command.append("--use_amp")
        commands.append(command)
    if args.execute:
        inputs = [root / args.train_csv, root / args.val_csv, root / args.test_csv]
        inputs += [features / f"esm_features_{split}.npy" for split in ("train", "val", "test")]
        inputs += [chemical_features / f"dmpnn_features_{split}.npy" for split in ("train", "val", "test")]
        missing = [str(path) for path in inputs if not path.is_file()]
        if missing:
            raise ValueError(f"Missing training inputs (extract features first): {missing}")
        if representation != "coconut":
            for split in ("train", "val", "test"):
                manifest_path = chemical_features / f"{split}.manifest.json"
                if not manifest_path.is_file():
                    raise ValueError(f"Missing control feature manifest: {split}")
                record = json.loads(manifest_path.read_text())
                if record["representation"] != representation:
                    raise ValueError(f"Control representation mismatch: {split}")
    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("model/config.json"))
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--chemical-feature-dir", type=Path,
                        help="Separate row-aligned chemical features; ESM arrays stay in --feature-dir")
    parser.add_argument("--chemical-representation", choices=("coconut", "chemeleon_official", "ecfp4"),
                        default="coconut", help="Record control representation in newly trained checkpoints")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, default=Path("splits/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("splits/validation.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("splits/ncaa_test.csv"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--use-amp", action="store_true", help="Enable CUDA mixed-precision training")
    parser.add_argument("--execute", action="store_true", help="Run training; otherwise preview only")
    args = parser.parse_args()
    try:
        commands = make_commands(args)
        print("EXECUTE" if args.execute else "PREVIEW ONLY: no training started", flush=True)
        for command in commands:
            display = ["python" if command[0] == sys.executable else command[0], *command[1:]]
            print(shlex.join(display), flush=True)
            if args.execute:
                subprocess.run(command, cwd=ROOT, check=True)
                if args.chemical_representation != "coconut":
                    import torch
                    path = Path(command[command.index("--output_dir") + 1]) / "best_model.pt"
                    checkpoint = torch.load(ROOT / path, map_location="cpu", weights_only=False)
                    checkpoint["chemical_representation"] = args.chemical_representation
                    checkpoint["inherited_trainer_feature_schema_version"] = checkpoint["feature_schema_version"]
                    checkpoint["feature_schema_version"] = f"esm1280_{args.chemical_representation}2048_v1"
                    torch.save(checkpoint, ROOT / path)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Training launcher failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
