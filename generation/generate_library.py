#!/usr/bin/env python3
"""Generate the four-family peptide library."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAMILIES = ("famp", "bap", "crp", "aasp")

def _derive_family_worker_seed(base_seed: int | None, family_index: int) -> int | None:
    if base_seed is None:
        return None
    return int(base_seed) + family_index * 100_003


def _build_per_family_target_counts(
    family_ids: Sequence[str],
    *,
    family_weights: Dict[str, float] | None,
    variants_per_family: int,
    target_count: int | None,
) -> dict[str, int]:
    if target_count is None:
        return {str(family_id): int(variants_per_family) for family_id in family_ids}

    if target_count <= 0:
        return {str(family_id): 0 for family_id in family_ids}

    raw_weights = [
        max(
            (
                float(family_weights.get(str(family_id), 1.0))
                if family_weights is not None
                else 1.0
            ),
            0.0,
        )
        for family_id in family_ids
    ]
    total_weight = sum(raw_weights)
    if total_weight <= 0:
        raw_weights = [1.0] * len(family_ids)
        total_weight = float(len(family_ids))

    raw_counts = [int(target_count) * weight / total_weight for weight in raw_weights]
    base_counts = [int(value) for value in raw_counts]
    remainder = int(target_count) - sum(base_counts)
    ranked_remainders = sorted(
        (
            raw_counts[index] - base_counts[index],
            index,
        )
        for index in range(len(family_ids))
    )
    for _, index in reversed(ranked_remainders[-remainder:]) if remainder > 0 else []:
        base_counts[index] += 1

    return {
        str(family_id): int(base_counts[index])
        for index, family_id in enumerate(family_ids)
    }


def _run_direct_assembly_family_worker(
    *,
    family_id: str,
    family_target: int,
    family_config_path: str | None,
    library_path: str | None,
    extra_library_paths: list[str] | None = None,
    worker_seed: int | None,
    variants_per_family: int,
    ncaa_density_override: tuple[float, float] | None,
    length_band_quotas: tuple[dict[str, float], ...] | None,
    natural_residue_min_weight: float,
    export_derivation_stages: bool,
) -> dict[str, Any]:
    from _paper_core.library import NcaaLibraryManager
    from _paper_core.engine import DirectAssemblyEngine
    from _paper_core.families import DirectAssemblyFamilyRegistry
    from _paper_core.types import LengthBandQuota

    library = NcaaLibraryManager(
        library_path,
        **({"extra_library_paths": extra_library_paths} if extra_library_paths else {}),
    )
    family_registry = DirectAssemblyFamilyRegistry.load_default(
        config_path=family_config_path,
    )
    engine = DirectAssemblyEngine(
        library=library,
        family_registry=family_registry,
        seed=worker_seed,
    )
    worker_quotas = (
        tuple(LengthBandQuota(**band) for band in length_band_quotas)
        if length_band_quotas
        else None
    )
    candidates = engine.generate_candidates(
        families=(family_id,),
        family_weights=None,
        variants_per_family=int(variants_per_family),
        target_count=int(family_target),
        similarity_dedup_min_distance=0,
        ncaa_density_override=ncaa_density_override,
        length_band_quotas=worker_quotas,
        natural_residue_min_weight=float(natural_residue_min_weight),
        export_derivation_stages=bool(export_derivation_stages),
        progress_callback=None,
    )
    records = [candidate.to_dict() for candidate in candidates]
    success_count = sum(1 for record in records if bool(record.get("success")))
    return {
        "family_id": family_id,
        "family_target": int(family_target),
        "attempt_count": int(engine.last_run_stats["attempt_count"]),
        "success_count": int(success_count),
        "candidate_records": records,
    }

def run_paper_generation(config: dict, output_dir: Path, *, smoke_count: int | None = None) -> dict:
    """Generate each family in a separate worker and merge in configured family order."""
    import pandas as pd
    settings = config["direct_assembly"]
    if tuple(settings["families"]) != FAMILIES or settings["seed"] != 2024 or settings["num_workers"] != 4:
        raise ValueError("Set families to ['famp', 'bap', 'crp', 'aasp'], seed to 2024, and num_workers to 4")
    if settings.get("similarity_dedup_min_distance", 0) != 0 or settings.get("family_length_band_quotas") or settings.get("ncaa_density_override"):
        raise ValueError("Set similarity_dedup_min_distance to 0 and leave family_length_band_quotas and ncaa_density_override unset")
    total = int(settings["target_count"] if smoke_count is None else smoke_count)
    if total < 16:
        raise ValueError("At least 16 candidates are required to exercise the four families and length bands")
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    library = HERE / settings["library_path"]
    family_config = HERE / settings["family_config_path"]
    os.environ["PEPGENIUS_NCAA_LIBRARY_PATH"] = str(library)
    targets = _build_per_family_target_counts(FAMILIES, family_weights=settings["family_weights"],
        variants_per_family=settings["variants_per_family"], target_count=total)
    records = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(_run_direct_assembly_family_worker,
            family_id=family, family_target=targets[family],
            family_config_path=str(family_config), library_path=str(library), extra_library_paths=[],
            worker_seed=_derive_family_worker_seed(settings["seed"], index),
            variants_per_family=settings["variants_per_family"], ncaa_density_override=None,
            length_band_quotas=tuple(settings["length_band_quotas"]),
            natural_residue_min_weight=settings["natural_residue_min_weight"],
            export_derivation_stages=False) for index, family in enumerate(FAMILIES)]
        for job in jobs:
            records.extend(job.result()["candidate_records"])
    frame = pd.DataFrame(records)
    if len(frame) != total or "success" not in frame or not frame["success"].eq(True).all():
        raise RuntimeError("Generation did not produce the requested number of successful candidates")
    output = output_dir / "candidates.csv"
    frame.to_csv(output, index=False, encoding="utf-8")
    report = {"mode": "smoke" if smoke_count is not None else "paper_library",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "seed": settings["seed"],
        "num_workers": 4, "rows": len(frame), "family_counts": frame.family_id.value_counts().to_dict(),
        "candidate_file": "candidates.csv", "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "config.yaml", family_config, library)}}
    if smoke_count is None:
        sys.path.insert(0, str(ROOT / "scripts"))
        from compare_generation import compare, DEFAULT_REFERENCE
        comparison = compare(output, DEFAULT_REFERENCE)
        report["comparison"] = comparison
        report["status"] = comparison["status"]
    else:
        report["status"] = "smoke_completed"
    (output_dir / "generation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] == "failed":
        raise RuntimeError("Generated library identities do not match the reference table; see generation_summary.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--smoke-count", type=int, help="Run a small smoke-test library generation with N candidates")
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    print(json.dumps(run_paper_generation(config, args.output_dir, smoke_count=args.smoke_count), indent=2))


if __name__ == "__main__":
    main()
