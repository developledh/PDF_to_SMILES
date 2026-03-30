"""
ocr_extractor.py
----------------
Run Tesseract OCR on rendered page images to extract text with bounding boxes.
Also attempts pdfplumber table extraction as a secondary source.
Results are cached as JSON to avoid re-running slow OCR on repeated runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pytesseract
from PIL import Image
from loguru import logger

import config


# ─── OCR helpers ─────────────────────────────────────────────────────────────

def _preprocess_for_ocr(pil_image: Image.Image) -> Image.Image:
    """
    Convert to grayscale and apply adaptive thresholding to improve OCR accuracy
    on scanned / JPEG-compressed documents.
    """
    gray = np.array(pil_image.convert("L"))
    # Adaptive Gaussian thresholding works better than global on uneven lighting
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,
        C=10,
    )
    return Image.fromarray(binary)


def ocr_page_image(
    page_image: Image.Image,
    lang: str = "eng",
    psm: int = 6,
    min_conf: float = 20.0,
) -> list[dict]:
    """
    Run Tesseract on a full page PIL image and return word-level tokens.

    Each token dict:
      {
        "text":     str,
        "left":     int,   # pixels
        "top":      int,
        "width":    int,
        "height":   int,
        "conf":     float,
        "block_num": int,
        "line_num":  int,
      }
    Only tokens with conf > min_conf and non-empty text are returned.
    """
    processed = _preprocess_for_ocr(page_image)
    cfg = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(
        processed,
        lang=lang,
        config=cfg,
        output_type=pytesseract.Output.DICT,
    )

    tokens = []
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        conf = float(data["conf"][i])
        if not text or conf < min_conf:
            continue
        tokens.append(
            {
                "text":      text,
                "left":      int(data["left"][i]),
                "top":       int(data["top"][i]),
                "width":     int(data["width"][i]),
                "height":    int(data["height"][i]),
                "conf":      conf,
                "block_num": int(data["block_num"][i]),
                "line_num":  int(data["line_num"][i]),
            }
        )
    logger.debug(f"    OCR: {len(tokens)} word tokens extracted")
    return tokens


def ocr_page_to_lines(word_tokens: list[dict]) -> list[dict]:
    """
    Group word tokens into text lines using (block_num, line_num) keys.

    Each line dict:
      {
        "text":     str,         # full line text (words joined with spaces)
        "bbox_px":  (l, t, r, b),
        "avg_conf": float,
        "tokens":   list[dict],
      }
    """
    from collections import defaultdict

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for tok in word_tokens:
        key = (tok["block_num"], tok["line_num"])
        groups[key].append(tok)

    lines = []
    for key in sorted(groups.keys()):
        toks = groups[key]
        text = " ".join(t["text"] for t in toks)
        lefts  = [t["left"] for t in toks]
        tops   = [t["top"] for t in toks]
        rights = [t["left"] + t["width"] for t in toks]
        bots   = [t["top"] + t["height"] for t in toks]
        avg_conf = sum(t["conf"] for t in toks) / len(toks)
        lines.append(
            {
                "text":     text,
                "bbox_px":  (min(lefts), min(tops), max(rights), max(bots)),
                "avg_conf": avg_conf,
                "tokens":   toks,
            }
        )
    return lines


def ocr_region(
    page_image: Image.Image,
    bbox_px: tuple[int, int, int, int],
    psm: int = 7,
    lang: str = "eng",
) -> str:
    """
    OCR a specific rectangular crop of the page image.
    psm=7 (single text line) is better for short molecule name labels.
    Returns the extracted text string (stripped).
    """
    l, t, r, b = bbox_px
    # Add small padding
    pad = 5
    l, t, r, b = max(0, l - pad), max(0, t - pad), r + pad, b + pad
    crop = page_image.crop((l, t, r, b))
    processed = _preprocess_for_ocr(crop)
    cfg = f"--oem 3 --psm {psm}"
    text = pytesseract.image_to_string(processed, lang=lang, config=cfg)
    return text.strip()


# ─── Table extraction ────────────────────────────────────────────────────────

def extract_tables_pdfplumber(
    pdf_path: str,
    page_num: int,  # 0-indexed
) -> list[list[list[str | None]]]:
    """
    Use pdfplumber to extract tables from the given page.
    Returns list of tables (each table = list of rows = list of cell strings).
    Returns [] for scanned PDFs where no selectable text exists.
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[page_num]
            tables = page.extract_tables()
            if tables:
                logger.debug(
                    f"    pdfplumber: {len(tables)} table(s) on page {page_num + 1}"
                )
            return tables or []
    except Exception as exc:
        logger.debug(f"    pdfplumber failed on page {page_num + 1}: {exc}")
        return []


# ─── OCR Cache ───────────────────────────────────────────────────────────────

def _cache_path(pdf_stem: str, page_num: int) -> Path:
    return Path(config.OCR_CACHE_DIR) / f"{pdf_stem}_page_{page_num:04d}.json"


def load_ocr_cache(pdf_stem: str, page_num: int) -> list[dict] | None:
    """Load cached OCR lines from disk. Returns None if no cache exists."""
    p = _cache_path(pdf_stem, page_num)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            logger.debug(f"    OCR cache hit: {p.name}")
            return data
        except Exception:
            pass
    return None


def save_ocr_cache(pdf_stem: str, page_num: int, lines: list[dict]) -> None:
    """Save OCR lines to disk for future re-use."""
    Path(config.OCR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    p = _cache_path(pdf_stem, page_num)
    # Serialize — bbox_px tuples → lists (JSON-safe)
    serialisable = []
    for line in lines:
        entry = dict(line)
        entry["bbox_px"] = list(line["bbox_px"])
        entry.pop("tokens", None)   # skip verbose token list in cache
        serialisable.append(entry)
    p.write_text(json.dumps(serialisable, ensure_ascii=False, indent=2))


def deserialise_cached_lines(data: list[dict]) -> list[dict]:
    """Convert cached JSON lines back to the expected format (bbox_px as tuple)."""
    lines = []
    for entry in data:
        line = dict(entry)
        if isinstance(line.get("bbox_px"), list):
            line["bbox_px"] = tuple(line["bbox_px"])
        line.setdefault("tokens", [])
        lines.append(line)
    return lines


# ─── Apply NFA OCR corrections ───────────────────────────────────────────────

def apply_ocr_corrections(text: str) -> str:
    """Apply known OCR error corrections for NFA molecule names."""
    for wrong, correct in config.NFA_OCR_CORRECTIONS.items():
        text = text.replace(wrong, correct)
    return text
