"""
csv_exporter.py
---------------
Aggregate per-structure records from all pages/PDFs and export to CSV.
Includes Tanimoto-based deduplication across structures within the same PDF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

import config
import smiles_validator


# ─── CSV schema ──────────────────────────────────────────────────────────────

COLUMNS = [
    "molecule_name",
    "smiles",
    "raw_smiles",
    "homo",
    "lumo",
    "source_pdf",
    "page_num",
    "confidence_smiles",
    "valid_smiles",
    "smiles_method",
    "homo_source",
    "lumo_source",
    "structure_score",
    "name_confidence",
    "multi_structure_flag",
    "num_atoms",
    "mol_weight",
    "homo_lumo_plausible",
    "plausibility_warnings",
]


def build_record(
    pdf_path: str,
    page_num: int,                        # 1-indexed
    structure_score: float,
    multi_structure_flag: bool,
    # SMILES
    raw_smiles: str,
    confidence_smiles: float,
    smiles_method: str,
    # Validation
    valid_smiles: bool,
    canonical_smiles: Optional[str],
    num_atoms: Optional[int],
    mol_weight: Optional[float],
    # Name
    molecule_name: Optional[str],
    name_confidence: float,
    # HOMO/LUMO
    homo: Optional[float],
    lumo: Optional[float],
    homo_source: Optional[str],
    lumo_source: Optional[str],
    # Plausibility
    homo_lumo_plausible: bool,
    plausibility_warnings: list[str],
) -> dict:
    """Construct a single CSV row dict."""
    return {
        "molecule_name":        molecule_name,
        "smiles":               canonical_smiles,
        "raw_smiles":           raw_smiles or None,
        "homo":                 homo,
        "lumo":                 lumo,
        "source_pdf":           Path(pdf_path).name,
        "page_num":             page_num,
        "confidence_smiles":    round(confidence_smiles, 4),
        "valid_smiles":         valid_smiles,
        "smiles_method":        smiles_method,
        "homo_source":          homo_source,
        "lumo_source":          lumo_source,
        "structure_score":      round(structure_score, 4),
        "name_confidence":      round(name_confidence, 4),
        "multi_structure_flag": multi_structure_flag,
        "num_atoms":            num_atoms,
        "mol_weight":           mol_weight,
        "homo_lumo_plausible":  homo_lumo_plausible,
        "plausibility_warnings": "; ".join(plausibility_warnings) if plausibility_warnings else "",
    }


# ─── Deduplication ───────────────────────────────────────────────────────────

def deduplicate_records(
    records: list[dict],
    similarity_threshold: float = config.DEDUP_TANIMOTO_THRESHOLD,
) -> list[dict]:
    """
    Remove near-duplicate rows (same PDF, Tanimoto similarity ≥ threshold).
    Keeps the record with the highest confidence_smiles.
    Records with invalid SMILES are never removed (they cannot be compared).
    """
    if not records:
        return records

    # Group by source_pdf
    from collections import defaultdict
    by_pdf: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_pdf[rec["source_pdf"]].append(idx)

    keep_indices: set[int] = set()

    for pdf_name, indices in by_pdf.items():
        valid_indices = [i for i in indices if records[i]["valid_smiles"] and records[i]["smiles"]]
        invalid_indices = [i for i in indices if i not in valid_indices]

        # Always keep invalid records (can't dedup without valid SMILES)
        keep_indices.update(invalid_indices)

        # Dedup valid records
        removed: set[int] = set()
        # Sort by confidence descending so we keep the best one
        valid_indices.sort(key=lambda i: records[i]["confidence_smiles"], reverse=True)

        for i in range(len(valid_indices)):
            if valid_indices[i] in removed:
                continue
            keep_indices.add(valid_indices[i])
            smiles_i = records[valid_indices[i]]["smiles"]
            for j in range(i + 1, len(valid_indices)):
                if valid_indices[j] in removed:
                    continue
                smiles_j = records[valid_indices[j]]["smiles"]
                sim = smiles_validator.smiles_similarity(smiles_i, smiles_j)
                if sim is not None and sim >= similarity_threshold:
                    removed.add(valid_indices[j])

    original_count = len(records)
    deduped = [rec for i, rec in enumerate(records) if i in keep_indices]
    removed_count = original_count - len(deduped)
    if removed_count:
        logger.info(f"Deduplication: removed {removed_count} near-duplicate record(s)")
    return deduped


# ─── Export ──────────────────────────────────────────────────────────────────

def export_csv(
    records: list[dict],
    output_path: str,
) -> str:
    """
    Write records to a CSV file.
    Creates parent directories if needed.
    Returns the output path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records, columns=COLUMNS)
    # Sort for reproducible output
    df.sort_values(
        by=["source_pdf", "page_num", "molecule_name"],
        na_position="last",
        inplace=True,
    )
    df.reset_index(drop=True, inplace=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    logger.info(f"Exported {len(df)} record(s) → {output_path}")
    return output_path


def print_summary(records: list[dict]) -> None:
    """Print extraction statistics to stdout."""
    total = len(records)
    if total == 0:
        print("No records extracted.")
        return

    has_name    = sum(1 for r in records if r.get("molecule_name"))
    valid_smiles = sum(1 for r in records if r.get("valid_smiles"))
    has_homo    = sum(1 for r in records if r.get("homo") is not None)
    has_lumo    = sum(1 for r in records if r.get("lumo") is not None)
    plausible   = sum(1 for r in records if r.get("homo_lumo_plausible"))

    print("\n" + "=" * 50)
    print("Extraction Summary")
    print("=" * 50)
    print(f"  Total structures detected : {total}")
    print(f"  With molecule name        : {has_name}  ({100*has_name//total}%)")
    print(f"  Valid SMILES              : {valid_smiles}  ({100*valid_smiles//total}%)")
    print(f"  With HOMO value           : {has_homo}  ({100*has_homo//total}%)")
    print(f"  With LUMO value           : {has_lumo}  ({100*has_lumo//total}%)")
    print(f"  Plausible HOMO/LUMO       : {plausible}")
    print("=" * 50 + "\n")
