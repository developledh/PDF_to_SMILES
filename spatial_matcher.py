"""
spatial_matcher.py
------------------
Match chemical structure images to molecule name labels and HOMO/LUMO values
using spatial proximity of bounding boxes on the rendered page.
"""

from __future__ import annotations

import math
import re
from difflib import get_close_matches
from typing import Optional

from loguru import logger

import config


# ─── Molecule name likelihood scoring ────────────────────────────────────────

_MOLECULE_NAME_RE = re.compile(
    r"^[A-Za-z0-9\-/(),:\.]+$"  # no spaces, chemist-style abbreviations
)

def score_candidate_as_molecule_name(text: str) -> float:
    """
    Heuristic score 0–1 for whether a text string looks like a molecule name.

    Criteria:
      - Length 2–30 chars                            +0.20
      - Matches NFA name pattern (upper+digits/dash) +0.25
      - Contains an NFA hint substring               +0.25
      - No spaces (or ≤1 space)                      +0.15
      - Does NOT start with common English words      +0.15
    """
    text = text.strip()
    if len(text) < 2 or len(text) > 40:
        return 0.0

    score = 0.0

    # Length in reasonable range
    if 2 <= len(text) <= 30:
        score += 0.20

    # Pattern: uppercase letter(s) followed by digit(s) or hyphen, typical for NDI-2T, Y6, IT-4F
    if re.search(r"[A-Z]{1,5}[-–]?\d", text):
        score += 0.25

    # Contains known NFA substrings
    text_upper = text.upper()
    if any(hint.upper() in text_upper for hint in config.NFA_NAME_HINTS):
        score += 0.25

    # Not too many spaces (molecule names are compact)
    if text.count(" ") <= 1:
        score += 0.15

    # Does not look like a sentence fragment
    common_starts = {
        "the", "and", "with", "for", "from", "this", "that", "is", "are",
        "was", "were", "in", "of", "to", "a", "an", "as", "at", "by",
        "figure", "table", "scheme", "ref", "note", "see",
    }
    first_word = text.lower().split()[0] if text.split() else ""
    if first_word not in common_starts:
        score += 0.15

    return min(score, 1.0)


# ─── Spatial proximity helpers ────────────────────────────────────────────────

def _centroid(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    l, t, r, b = bbox
    return ((l + r) / 2.0, (t + b) / 2.0)


def _zone_weighted_distance(
    struct_bbox: tuple[int, int, int, int],
    label_bbox:  tuple[int, int, int, int],
) -> float:
    """
    Compute a zone-weighted distance between structure and label centroids.
    Labels directly above/below are preferred (weight=1.0) over left/right (weight=1.5).
    """
    sx, sy = _centroid(struct_bbox)
    lx, ly = _centroid(label_bbox)
    dx = abs(lx - sx)
    dy = abs(ly - sy)
    euclidean = math.sqrt(dx * dx + dy * dy)
    # Prefer above/below: if vertical distance dominates, no penalty
    zone_weight = 1.0 if dy >= dx else config.SIDE_ZONE_PENALTY
    return zone_weight * euclidean


# ─── Name matching ────────────────────────────────────────────────────────────

def find_candidate_labels(
    ocr_lines: list[dict],
    structure_bbox_px: tuple[int, int, int, int],
    search_radius_px: int = config.MAX_PROXIMITY_PX,
) -> list[dict]:
    """
    Find OCR lines whose centroid is within search_radius_px of the structure centroid.
    Returns lines sorted by zone-weighted distance (nearest first).
    """
    sx, sy = _centroid(structure_bbox_px)
    candidates = []
    for line in ocr_lines:
        lx, ly = _centroid(line["bbox_px"])
        euclidean = math.sqrt((lx - sx) ** 2 + (ly - sy) ** 2)
        if euclidean <= search_radius_px:
            dist = _zone_weighted_distance(structure_bbox_px, line["bbox_px"])
            candidates.append({**line, "_dist": dist})

    candidates.sort(key=lambda x: x["_dist"])
    return candidates


def match_structure_to_name(
    structure: dict,
    ocr_lines: list[dict],
) -> dict:
    """
    Find the best molecule name label for a structure.

    Returns:
      {
        "molecule_name":   str | None,
        "name_bbox_px":    tuple | None,
        "name_confidence": float,
        "name_distance_px": float,
      }
    """
    candidates = find_candidate_labels(
        ocr_lines,
        structure["bbox_px"],
        search_radius_px=config.MAX_PROXIMITY_PX,
    )

    best_name = None
    best_conf = 0.0
    best_dist = float("inf")
    best_bbox = None

    for candidate in candidates:
        text = candidate["text"].strip()
        if not text:
            continue
        name_score = score_candidate_as_molecule_name(text)
        if name_score < 0.25:
            continue

        # Combined score: name likelihood weighted higher than proximity
        # (proximity is already filtered by search_radius_px)
        combined = name_score * 0.7 + (1.0 - candidate["_dist"] / config.MAX_PROXIMITY_PX) * 0.3

        if combined > best_conf:
            best_conf = combined
            best_name = text
            best_dist = candidate["_dist"]
            best_bbox = candidate["bbox_px"]

    if best_name:
        # Apply known OCR corrections
        from ocr_extractor import apply_ocr_corrections
        best_name = apply_ocr_corrections(best_name)
        logger.debug(
            f"    Name match: '{best_name}' conf={best_conf:.2f} dist={best_dist:.0f}px"
        )

    return {
        "molecule_name":    best_name,
        "name_bbox_px":     best_bbox,
        "name_confidence":  best_conf,
        "name_distance_px": best_dist,
    }


def resolve_name_conflicts(
    match_results: list[tuple[dict, dict]],
) -> list[tuple[dict, dict]]:
    """
    If two structures share the same best name, keep the match for the closer one
    and clear the other's name.

    Input/output: list of (structure, match_result) pairs.
    """
    name_to_best: dict[str, tuple[float, int]] = {}  # name → (dist, idx)
    for idx, (struct, match) in enumerate(match_results):
        name = match.get("molecule_name")
        if name is None:
            continue
        dist = match.get("name_distance_px", float("inf"))
        if name not in name_to_best or dist < name_to_best[name][0]:
            name_to_best[name] = (dist, idx)

    resolved = []
    for idx, (struct, match) in enumerate(match_results):
        name = match.get("molecule_name")
        if name and name_to_best.get(name, (None, idx))[1] != idx:
            # This structure lost the conflict — clear its name
            match = dict(match)
            match["molecule_name"] = None
            match["name_confidence"] = 0.0
        resolved.append((struct, match))
    return resolved


# ─── HOMO / LUMO extraction ───────────────────────────────────────────────────

# Normalise various dash characters that OCR may produce
_DASH_RE = re.compile(r"[−–—]")

# Patterns for HOMO/LUMO values
_HL_PATTERNS = [
    # "HOMO = -5.21 eV" or "HOMO: -5.21"
    re.compile(r"HOMO\s*[=:]\s*(-?\d+\.\d+)", re.IGNORECASE),
    re.compile(r"LUMO\s*[=:]\s*(-?\d+\.\d+)", re.IGNORECASE),
    # "E_HOMO = -5.21" or "Ehomo -5.21"
    re.compile(r"E[_\s]?[Hh]omo\s*[=:]\s*(-?\d+\.\d+)"),
    re.compile(r"E[_\s]?[Ll]umo\s*[=:]\s*(-?\d+\.\d+)"),
    # Standalone float in eV range preceded by HOMO/LUMO keyword anywhere in line
    re.compile(r"(-\d+\.\d+)\s*eV", re.IGNORECASE),
]

_HOMO_KW = re.compile(r"\bHOMO\b", re.IGNORECASE)
_LUMO_KW = re.compile(r"\bLUMO\b", re.IGNORECASE)


def _normalise_text(text: str) -> str:
    return _DASH_RE.sub("-", text)


def _extract_float(text: str, keyword_re: re.Pattern) -> Optional[float]:
    """Extract a float value near a keyword (HOMO or LUMO) in text."""
    norm = _normalise_text(text)
    # Try explicit "HOMO = -5.21" style first
    m = re.search(
        keyword_re.pattern + r"\s*[=:]\s*(-?\d+\.\d+)", norm, re.IGNORECASE
    )
    if m:
        return float(m.group(1))
    # Fallback: keyword present in line, extract nearest float
    if keyword_re.search(norm):
        floats = re.findall(r"-\d+\.\d+", norm)
        if floats:
            return float(floats[0])
    return None


def _value_in_range(value: float, lo: float, hi: float) -> bool:
    return lo <= value <= hi


def extract_homo_lumo_from_lines(
    ocr_lines: list[dict],
    structure_bbox_px: tuple[int, int, int, int],
    search_radius_px: int = config.HOMO_LUMO_SEARCH_PX,
) -> dict:
    """
    Search OCR lines near the structure for HOMO/LUMO values.

    Returns:
      {
        "homo":       float | None,
        "lumo":       float | None,
        "homo_source": "ocr_text" | None,
        "lumo_source": "ocr_text" | None,
      }
    """
    candidates = find_candidate_labels(
        ocr_lines, structure_bbox_px, search_radius_px=search_radius_px
    )

    homo: Optional[float] = None
    lumo: Optional[float] = None

    for cand in candidates:
        text = _normalise_text(cand["text"])

        if homo is None:
            val = _extract_float(text, _HOMO_KW)
            if val is not None and _value_in_range(val, config.HOMO_MIN_EV, config.HOMO_MAX_EV):
                homo = val

        if lumo is None:
            val = _extract_float(text, _LUMO_KW)
            if val is not None and _value_in_range(val, config.LUMO_MIN_EV, config.LUMO_MAX_EV):
                lumo = val

        if homo is not None and lumo is not None:
            break

    return {
        "homo":        homo,
        "lumo":        lumo,
        "homo_source": "ocr_text" if homo is not None else None,
        "lumo_source": "ocr_text" if lumo is not None else None,
    }


def match_homo_lumo_from_tables(
    tables: list[list[list]],
    molecule_name: Optional[str],
) -> dict:
    """
    Search pdfplumber-extracted tables for rows with the molecule name
    and columns containing HOMO/LUMO values.

    Returns same dict shape as extract_homo_lumo_from_lines.
    Returns all None if no match found (common for scanned PDFs).
    """
    result = {"homo": None, "lumo": None, "homo_source": None, "lumo_source": None}
    if not tables or not molecule_name:
        return result

    name_lower = molecule_name.lower()

    for table in tables:
        if not table:
            continue
        # Detect header row
        header = [str(c or "").lower() for c in table[0]]
        homo_col = next(
            (i for i, h in enumerate(header) if "homo" in h or "e_homo" in h), None
        )
        lumo_col = next(
            (i for i, h in enumerate(header) if "lumo" in h or "e_lumo" in h), None
        )
        name_col = next(
            (i for i, h in enumerate(header) if "name" in h or "compound" in h or "molecule" in h),
            None,
        )

        if name_col is None:
            # Try to find the column where molecule_name appears
            for row in table[1:]:
                for ci, cell in enumerate(row):
                    if cell and name_lower in str(cell).lower():
                        name_col = ci
                        break
                if name_col is not None:
                    break

        if name_col is None:
            continue

        for row in table[1:]:
            if name_col >= len(row):
                continue
            cell_name = str(row[name_col] or "").lower()
            if name_lower not in cell_name:
                continue

            if homo_col is not None and homo_col < len(row):
                try:
                    val = float(_normalise_text(str(row[homo_col])))
                    if _value_in_range(val, config.HOMO_MIN_EV, config.HOMO_MAX_EV):
                        result["homo"] = val
                        result["homo_source"] = "ocr_table"
                except ValueError:
                    pass

            if lumo_col is not None and lumo_col < len(row):
                try:
                    val = float(_normalise_text(str(row[lumo_col])))
                    if _value_in_range(val, config.LUMO_MIN_EV, config.LUMO_MAX_EV):
                        result["lumo"] = val
                        result["lumo_source"] = "ocr_table"
                except ValueError:
                    pass

    return result
