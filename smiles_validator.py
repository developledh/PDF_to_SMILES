"""
smiles_validator.py
-------------------
Validate and canonicalize SMILES strings using RDKit.
Also computes basic molecular descriptors and HOMO/LUMO plausibility checks.
"""

from __future__ import annotations

from typing import Optional

from loguru import logger

import config


def validate_smiles(smiles: str) -> dict:
    """
    Parse and validate a SMILES string with RDKit.

    Returns:
      {
        "valid":            bool,
        "canonical_smiles": str | None,
        "mol_weight":       float | None,
        "num_atoms":        int | None,
        "num_rings":        int | None,
        "has_aromatic":     bool | None,
        "error":            str | None,
      }
    """
    result = {
        "valid": False,
        "canonical_smiles": None,
        "mol_weight": None,
        "num_atoms": None,
        "num_rings": None,
        "has_aromatic": None,
        "error": None,
    }

    if not smiles or not smiles.strip():
        result["error"] = "empty_smiles"
        return result

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit import RDLogger

        # Suppress RDKit's own stderr warnings (we capture them in "error" field)
        RDLogger.DisableLog("rdApp.*")

        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None:
            result["error"] = "rdkit_parse_failed"
            return result

        result["valid"] = True
        result["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True)
        result["mol_weight"] = round(Descriptors.MolWt(mol), 3)
        result["num_atoms"] = mol.GetNumAtoms()
        result["num_rings"] = rdMolDescriptors.CalcNumRings(mol)
        result["has_aromatic"] = any(
            atom.GetIsAromatic() for atom in mol.GetAtoms()
        )

    except ImportError:
        result["error"] = "rdkit_not_installed"
        logger.error("RDKit is not installed — SMILES validation disabled")
    except Exception as exc:
        result["error"] = str(exc)

    return result


def batch_validate(smiles_list: list[str]) -> list[dict]:
    """Validate a list of SMILES strings. Returns one dict per input."""
    return [validate_smiles(s) for s in smiles_list]


def smiles_similarity(smiles_a: str, smiles_b: str) -> Optional[float]:
    """
    Compute Tanimoto similarity using Morgan fingerprints (radius=2).
    Returns None if either SMILES is invalid.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, DataStructs

        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            return None

        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, radius=2, nBits=2048)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, radius=2, nBits=2048)
        return DataStructs.TanimotoSimilarity(fp_a, fp_b)

    except Exception:
        return None


def estimate_homo_lumo_plausibility(
    canonical_smiles: Optional[str],
    homo: Optional[float],
    lumo: Optional[float],
) -> dict:
    """
    Sanity-check HOMO/LUMO values against the known ranges for NFA molecules.

    Returns:
      {
        "plausible": bool,
        "warnings":  list[str],
      }
    """
    warnings = []

    if homo is not None:
        if not (config.HOMO_MIN_EV <= homo <= config.HOMO_MAX_EV):
            warnings.append(
                f"HOMO {homo:.2f} eV outside expected range "
                f"[{config.HOMO_MIN_EV}, {config.HOMO_MAX_EV}]"
            )

    if lumo is not None:
        if not (config.LUMO_MIN_EV <= lumo <= config.LUMO_MAX_EV):
            warnings.append(
                f"LUMO {lumo:.2f} eV outside expected range "
                f"[{config.LUMO_MIN_EV}, {config.LUMO_MAX_EV}]"
            )

    if homo is not None and lumo is not None:
        if lumo >= homo:
            warnings.append(
                f"LUMO ({lumo:.2f}) ≥ HOMO ({homo:.2f}) — physically impossible"
            )
        else:
            bandgap = homo - lumo
            if not (config.MIN_BANDGAP_EV <= bandgap <= config.MAX_BANDGAP_EV):
                warnings.append(
                    f"Band gap {bandgap:.2f} eV outside expected range "
                    f"[{config.MIN_BANDGAP_EV}, {config.MAX_BANDGAP_EV}]"
                )

    return {"plausible": len(warnings) == 0, "warnings": warnings}
