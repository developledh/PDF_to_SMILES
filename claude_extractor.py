"""
claude_extractor.py
-------------------
Use Anthropic Claude API (vision) to extract HOMO/LUMO values and molecule names
from PDF page images. Used as a fallback when OCR-based extraction fails or returns
no results.

Setup:
  pip install anthropic
  export ANTHROPIC_API_KEY="sk-ant-..."

The module degrades gracefully: if the API key is missing or the package is not
installed, all functions return empty results without raising exceptions.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Optional

from PIL import Image
from loguru import logger

import config


# ─── Client management ───────────────────────────────────────────────────────

_client = None          # lazy singleton
_client_available: Optional[bool] = None


def _build_client():
    """Return an Anthropic client, or None if unavailable."""
    try:
        import anthropic  # type: ignore
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            logger.warning(
                "ANTHROPIC_API_KEY not set — Claude extraction disabled. "
                "Set the env var to enable vision-based HOMO/LUMO extraction."
            )
            return None
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        logger.debug("anthropic package not installed — Claude extraction disabled")
        return None


def _get_client():
    global _client, _client_available
    if _client_available is None:
        _client = _build_client()
        _client_available = _client is not None
    return _client


def is_available() -> bool:
    """Return True if Claude API is configured and ready."""
    return _get_client() is not None


# ─── Image utilities ──────────────────────────────────────────────────────────

def _pil_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL image to base64."""
    buf = io.BytesIO()
    image.save(buf, format=format)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def _scale_image_for_api(image: Image.Image, max_dim: int = 1568) -> Image.Image:
    """
    Resize image so neither dimension exceeds max_dim (Claude API limit).
    Maintains aspect ratio.
    """
    w, h = image.size
    if w <= max_dim and h <= max_dim:
        return image
    scale = max_dim / max(w, h)
    return image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


# ─── HOMO / LUMO extraction ───────────────────────────────────────────────────

_HOMO_LUMO_PROMPT = """\
You are a chemistry data extraction assistant specialising in organic semiconductor papers.

Examine this image (a page or region from a scientific paper) and extract HOMO and LUMO \
energy levels. Look for:
  • Tables with headers: HOMO, LUMO, E_HOMO, E_LUMO, Eg, Eopt, IP, EA
  • Inline text: "HOMO = −5.21 eV", "LUMO level of −3.45 eV", etc.
  • Energy-level diagrams with numerical labels
  • Valid HOMO range: −7.0 to −4.0 eV  |  Valid LUMO range: −5.0 to −2.0 eV

{name_clause}

Respond with ONLY a JSON object — no prose, no markdown:
{{
  "homo": <number or null>,
  "lumo": <number or null>,
  "bandgap": <number or null>,
  "confidence": "high" | "medium" | "low",
  "notes": "<brief explanation or empty string>"
}}
"""

_NAME_CLAUSE = "Focus specifically on the molecule named '{name}'."
_NO_NAME_CLAUSE = "Return the first HOMO/LUMO pair you find, or null if none."


def extract_homo_lumo_claude(
    page_image: Image.Image,
    molecule_name: Optional[str] = None,
    model: str = config.CLAUDE_MODEL,
) -> dict:
    """
    Use Claude vision to extract HOMO/LUMO values from a page image.

    Args:
        page_image:     Full page or relevant crop as a PIL Image.
        molecule_name:  Optional name to focus the search (e.g. "Y6").
        model:          Claude model ID (from config.CLAUDE_MODEL).

    Returns:
        {
            "homo":        float | None,
            "lumo":        float | None,
            "bandgap":     float | None,
            "homo_source": "claude_vision" | None,
            "lumo_source": "claude_vision" | None,
        }
    """
    result = {
        "homo": None,
        "lumo": None,
        "bandgap": None,
        "homo_source": None,
        "lumo_source": None,
    }

    client = _get_client()
    if client is None:
        return result

    name_clause = (
        _NAME_CLAUSE.format(name=molecule_name) if molecule_name else _NO_NAME_CLAUSE
    )
    prompt = _HOMO_LUMO_PROMPT.format(name_clause=name_clause)

    try:
        img = _scale_image_for_api(page_image)
        img_b64 = _pil_to_base64(img)

        response = client.messages.create(
            model=model,
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        raw_text = response.content[0].text.strip()

        # Extract JSON block (handles markdown ```json ... ``` wrappers)
        json_match = re.search(r"\{.*?\}", raw_text, re.DOTALL)
        if not json_match:
            logger.debug(f"  Claude: no JSON found in response: {raw_text[:120]}")
            return result

        data = json.loads(json_match.group())
        confidence = data.get("confidence", "low")

        homo_raw = data.get("homo")
        lumo_raw = data.get("lumo")
        bg_raw   = data.get("bandgap")

        if homo_raw is not None:
            try:
                homo = float(homo_raw)
                if config.HOMO_MIN_EV <= homo <= config.HOMO_MAX_EV:
                    result["homo"] = homo
                    result["homo_source"] = "claude_vision"
                else:
                    logger.debug(f"  Claude: HOMO {homo} eV outside valid range")
            except (TypeError, ValueError):
                pass

        if lumo_raw is not None:
            try:
                lumo = float(lumo_raw)
                if config.LUMO_MIN_EV <= lumo <= config.LUMO_MAX_EV:
                    result["lumo"] = lumo
                    result["lumo_source"] = "claude_vision"
                else:
                    logger.debug(f"  Claude: LUMO {lumo} eV outside valid range")
            except (TypeError, ValueError):
                pass

        if bg_raw is not None:
            try:
                result["bandgap"] = float(bg_raw)
            except (TypeError, ValueError):
                pass

        logger.info(
            f"  Claude vision: HOMO={result['homo']} LUMO={result['lumo']} "
            f"bandgap={result['bandgap']} (confidence={confidence})"
        )

    except Exception as exc:
        logger.warning(f"  Claude extraction failed: {exc}")

    return result


# ─── Molecule name identification ─────────────────────────────────────────────

_NAME_PROMPT = """\
You are a chemistry assistant. Look at this image from an organic chemistry paper.

Identify the name or abbreviation of the main molecule shown. These are typically:
  • Short codes like Y6, BTP-eC9, IT-4F, ITIC, IEICO-4F, PM6, etc.
  • Directly labelled below or above the chemical structure
  • 2–25 characters, often uppercase + digits + hyphens

Respond with ONLY a JSON object:
{{"name": "<molecule name or null>", "confidence": "high" | "medium" | "low"}}
"""


# ─── Global table extraction (whole-PDF pre-pass) ────────────────────────────

_TABLE_PROMPT = """\
You are extracting data from a table in an organic semiconductor / perovskite solar cell paper.

Look at this page image. If it contains a table with HOMO and/or LUMO energy levels (in eV), \
extract ALL rows. Each row should have:
  - molecule name/abbreviation (e.g. NDI-1, DPNDI, Y6, ITIC, PFNDI...)
  - HOMO value (negative eV, range −7.0 to −4.0)
  - LUMO value (negative eV, range −5.0 to −2.0)
  - bandgap (Eg, optional)

If no such table exists on this page, return an empty list.

Respond with ONLY valid JSON, no explanation:
{
  "has_table": true | false,
  "rows": [
    {"name": "...", "homo": <number or null>, "lumo": <number or null>, "bandgap": <number or null>},
    ...
  ]
}
"""


def extract_table_from_page_claude(
    page_image: Image.Image,
    model: str = config.CLAUDE_MODEL,
) -> list[dict]:
    """
    Use Claude to extract all HOMO/LUMO rows from a page that may contain a data table.

    Returns list of dicts: [{"name": str, "homo": float|None, "lumo": float|None, "bandgap": float|None}]
    Returns [] if no table found or API unavailable.
    """
    client = _get_client()
    if client is None:
        return []

    try:
        img = _scale_image_for_api(page_image)
        img_b64 = _pil_to_base64(img)

        response = client.messages.create(
            model=model,
            max_tokens=2000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": _TABLE_PROMPT},
                    ],
                }
            ],
        )

        raw = response.content[0].text.strip()
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return []

        data = json.loads(json_match.group())
        if not data.get("has_table"):
            return []

        rows = []
        for row in data.get("rows", []):
            name = row.get("name")
            if not name:
                continue

            homo = row.get("homo")
            lumo = row.get("lumo")
            bg   = row.get("bandgap")

            try:
                homo = float(homo) if homo is not None else None
                if homo is not None and not (config.HOMO_MIN_EV <= homo <= config.HOMO_MAX_EV):
                    homo = None
            except (TypeError, ValueError):
                homo = None

            try:
                lumo = float(lumo) if lumo is not None else None
                if lumo is not None and not (config.LUMO_MIN_EV <= lumo <= config.LUMO_MAX_EV):
                    lumo = None
            except (TypeError, ValueError):
                lumo = None

            try:
                bg = float(bg) if bg is not None else None
            except (TypeError, ValueError):
                bg = None

            rows.append({"name": str(name).strip(), "homo": homo, "lumo": lumo, "bandgap": bg})

        if rows:
            logger.info(f"  Claude table: {len(rows)} molecule(s) extracted")
        return rows

    except Exception as exc:
        logger.warning(f"  Claude table extraction failed: {exc}")
        return []


def identify_molecule_name_claude(
    structure_image: Image.Image,
    context_image: Optional[Image.Image] = None,
    model: str = config.CLAUDE_MODEL,
) -> Optional[str]:
    """
    Use Claude vision to identify the molecule name from a structure image and
    optional surrounding context.

    Returns the molecule name string, or None if not found / API unavailable.
    """
    client = _get_client()
    if client is None:
        return None

    content = []

    # Primary: structure crop
    img = _scale_image_for_api(structure_image)
    content.append(
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": _pil_to_base64(img),
            },
        }
    )

    # Optional context: wider region around the structure
    if context_image is not None:
        ctx = _scale_image_for_api(context_image)
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": _pil_to_base64(ctx),
                },
            }
        )

    content.append({"type": "text", "text": _NAME_PROMPT})

    try:
        response = client.messages.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": content}],
        )
        raw = response.content[0].text.strip()
        json_match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if not json_match:
            return None
        data = json.loads(json_match.group())
        name = data.get("name")
        confidence = data.get("confidence", "low")
        if name and confidence != "low":
            logger.debug(f"  Claude name: '{name}' ({confidence})")
            return str(name)
    except Exception as exc:
        logger.debug(f"  Claude name identification failed: {exc}")

    return None
