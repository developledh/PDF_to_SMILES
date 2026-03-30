"""
structure_detector.py
---------------------
Classify extracted page images as chemical structures vs. other content
(photographs, logos, tables, decorative elements) using image heuristics.
"""

from __future__ import annotations

import statistics
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from loguru import logger

import config


# ─── Single-image heuristic classifier ───────────────────────────────────────

def is_chemical_structure(
    image: Image.Image,
) -> tuple[bool, float, str]:
    """
    Heuristic classifier for a single image.

    Returns (is_structure: bool, score: float 0-1, reason: str).
    Score ≥ STRUCTURE_SCORE_THRESHOLD → classified as chemical structure.
    """
    w, h = image.size

    # 1. Size filter (0.15 weight)
    if w < config.MIN_FIGURE_WIDTH_PX or h < config.MIN_FIGURE_HEIGHT_PX:
        return False, 0.0, f"too_small ({w}×{h})"

    aspect = w / h if h > 0 else 0.0

    # 2. Aspect ratio filter (0.10 weight)
    aspect_ok = config.MIN_ASPECT_RATIO <= aspect <= config.MAX_ASPECT_RATIO
    aspect_score = 0.10 if aspect_ok else 0.0

    if not aspect_ok:
        return False, aspect_score, f"bad_aspect ({aspect:.2f})"

    # Convert to numpy arrays for analysis
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    total_pixels = w * h

    # 3. White background fraction (0.25 weight)
    # Chemical structures are printed on white paper
    white_mask = np.all(rgb > 230, axis=2)
    white_frac = white_mask.sum() / total_pixels
    if white_frac < config.MIN_WHITE_FRACTION or white_frac > config.MAX_WHITE_FRACTION:
        return False, 0.0, f"bad_white_frac ({white_frac:.2f})"
    # Score: best in 0.5-0.92 range
    white_score = 0.25 * _bell_score(white_frac, 0.55, 0.92, 0.40, 0.98)

    # 4. Edge density (0.25 weight) — aromatic rings create many edges
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)
    edge_frac = edges.sum() / (255 * total_pixels)
    edge_score = 0.25 * _bell_score(
        edge_frac, config.MIN_EDGE_FRACTION, config.MAX_EDGE_FRACTION, 0.01, 0.50
    )

    # 5. Closed contour ratio (0.15 weight) — benzene rings are closed loops
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        closed = sum(
            1 for c in contours
            if cv2.arcLength(c, True) > 0 and cv2.contourArea(c) > 20
        )
        closed_ratio = closed / len(contours)
    else:
        closed_ratio = 0.0
    contour_score = 0.15 * min(closed_ratio / 0.3, 1.0)

    # 6. Low text density (0.10 weight)
    # Pure text pages have high text density; structures have some labels but mostly bonds
    # Use black pixel fraction as a rough proxy (text is black, bonds are black)
    black_mask = np.all(rgb < 50, axis=2)
    black_frac = black_mask.sum() / total_pixels
    # Structures: typically 0.02-0.25 black fraction
    text_score = 0.10 * _bell_score(black_frac, 0.02, 0.20, 0.005, 0.40)

    total_score = 0.10 + aspect_score + white_score + edge_score + contour_score + text_score
    # Size check contributes implicitly (we passed it)
    size_score = 0.15
    total_score = size_score + aspect_score + white_score + edge_score + contour_score + text_score

    is_struct = total_score >= config.STRUCTURE_SCORE_THRESHOLD
    reason = (
        f"score={total_score:.2f} "
        f"(white={white_frac:.2f} edge={edge_frac:.2f} "
        f"closed={closed_ratio:.2f} black={black_frac:.2f})"
    )
    return is_struct, total_score, reason


def _bell_score(
    value: float,
    good_min: float,
    good_max: float,
    hard_min: float,
    hard_max: float,
) -> float:
    """
    Returns 1.0 if value is in [good_min, good_max],
    0.0 if outside [hard_min, hard_max],
    linearly interpolated otherwise.
    """
    if value < hard_min or value > hard_max:
        return 0.0
    if good_min <= value <= good_max:
        return 1.0
    if value < good_min:
        return (value - hard_min) / max(good_min - hard_min, 1e-9)
    return (hard_max - value) / max(hard_max - good_max, 1e-9)


# ─── Page-level structure detection ──────────────────────────────────────────

def detect_structures_on_page(
    page_image: Image.Image,
    embedded_images: list[dict],
    page_matrix,        # fitz.Matrix — used for bbox conversion
    page_rect=None,     # fitz.Rect — page dimensions in PDF points (for relative size filter)
) -> list[dict]:
    """
    Run the heuristic classifier on all embedded images from a page.

    Also performs a secondary contour scan of the full page image to catch
    vector-drawn structures (those not stored as bitmap XObjects).

    Returns list of structure dicts:
      {
        "image":              PIL.Image,
        "bbox_px":            (l, t, r, b),  # pixels on rendered page
        "bbox_pdf":           fitz.Rect,
        "score":              float,
        "source":             "embedded" | "page_contour",
        "xref":               int | None,
        "multi_structure_flag": bool,
      }
    """
    import pdf_processor  # local import to avoid circular dependency

    structures = []

    # Compute page area for relative size filter
    page_area_pts = 0.0
    if page_rect is not None:
        page_area_pts = page_rect.width * page_rect.height

    # ── Embedded image XObjects ──
    for img_info in embedded_images:
        # Filter out full-page scans: images covering >35% of page area
        if page_area_pts > 0:
            bbox = img_info["bbox_pdf"]
            img_area = bbox.width * bbox.height
            if img_area / page_area_pts > 0.15:
                logger.debug(
                    f"    xref={img_info['xref']}: skipped (covers "
                    f"{100*img_area/page_area_pts:.0f}% of page — likely full-page scan)"
                )
                continue

        pil_img = pdf_processor.image_bytes_to_pil(img_info["image_bytes"])
        if pil_img is None:
            continue

        is_struct, score, reason = is_chemical_structure(pil_img)
        logger.debug(
            f"    xref={img_info['xref']} {pil_img.size} → {reason}"
        )
        if not is_struct:
            continue

        bbox_px = pdf_processor.bbox_pdf_to_pixels(img_info["bbox_pdf"], page_matrix)

        structures.append(
            {
                "image":    pil_img,
                "bbox_px":  bbox_px,
                "bbox_pdf": img_info["bbox_pdf"],
                "score":    score,
                "source":   "embedded",
                "xref":     img_info["xref"],
                "multi_structure_flag": False,
            }
        )

    # ── Flag composite (multi-structure) images ──
    if structures:
        widths = [s["bbox_px"][2] - s["bbox_px"][0] for s in structures]
        median_w = statistics.median(widths) if widths else 0
        threshold_w = median_w * config.MULTI_STRUCTURE_WIDTH_FACTOR
        for s in structures:
            w = s["bbox_px"][2] - s["bbox_px"][0]
            if w > threshold_w:
                s["multi_structure_flag"] = True
                logger.debug(
                    f"    xref={s['xref']}: marked multi_structure "
                    f"(width {w:.0f} > threshold {threshold_w:.0f})"
                )

    # ── Secondary: page-level contour scan for vector-drawn structures ──
    if config.VECTOR_SCAN_ENABLED:
        existing_bboxes = [s["bbox_px"] for s in structures]
        vector_structs = scan_page_for_vector_structures(
            page_image, existing_bboxes, page_matrix, page_rect
        )
        structures.extend(vector_structs)

    logger.info(
        f"  Structure detection: {len(structures)} candidate(s) found "
        f"({len(embedded_images)} embedded images checked)"
    )
    return structures


# ─── Vector structure detection (page-contour scan) ──────────────────────────

def _iou(
    box1: tuple[int, int, int, int],
    box2: tuple[int, int, int, int],
) -> float:
    """Intersection-over-Union for two (l, t, r, b) boxes."""
    xl = max(box1[0], box2[0])
    yt = max(box1[1], box2[1])
    xr = min(box1[2], box2[2])
    yb = min(box1[3], box2[3])
    if xr <= xl or yb <= yt:
        return 0.0
    inter = (xr - xl) * (yb - yt)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def scan_page_for_vector_structures(
    page_image: Image.Image,
    existing_bboxes_px: list[tuple[int, int, int, int]],
    page_matrix,
    page_rect=None,
) -> list[dict]:
    """
    Find chemical structures drawn as vector PDF paths (not embedded raster XObjects).

    Strategy:
      1. Binarise the rendered page (black strokes on white background).
      2. Morphologically dilate to merge nearby bonds/atoms into blobs.
      3. Extract bounding rectangles of each blob.
      4. Skip regions already found as embedded images (IoU overlap).
      5. Run `is_chemical_structure` on each surviving crop.

    Returns list of structure dicts (same schema as detect_structures_on_page).
    """
    import pdf_processor  # local import to avoid circular dependency

    rgb = np.array(page_image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Binarise: dark strokes → white foreground on black background
    _, binary = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)

    # Dilate to merge nearby strokes (bonds close to atoms, etc.)
    k = config.VECTOR_DILATION_PX
    kernel = np.ones((k, k), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_pixels = page_image.width * page_image.height
    page_area_pts = page_rect.width * page_rect.height if page_rect is not None else 0

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        # Size filters
        if area < config.VECTOR_MIN_AREA_PX:
            continue
        if area / total_pixels > config.VECTOR_MAX_PAGE_FRACTION:
            continue
        if w < config.MIN_FIGURE_WIDTH_PX or h < config.MIN_FIGURE_HEIGHT_PX:
            continue

        aspect = w / h if h > 0 else 0.0
        if aspect < config.MIN_ASPECT_RATIO or aspect > config.MAX_ASPECT_RATIO:
            continue

        bbox_px = (x, y, x + w, y + h)

        # Skip if substantially overlapping an already-found embedded image
        if any(_iou(bbox_px, eb) > config.VECTOR_IOU_THRESHOLD for eb in existing_bboxes_px):
            continue

        # Classify the crop
        crop = page_image.crop(bbox_px)
        is_struct, score, reason = is_chemical_structure(crop)
        logger.debug(f"    Vector cand {bbox_px}: {reason}")

        if not is_struct:
            continue

        bbox_pdf = pdf_processor.bbox_pixels_to_pdf(bbox_px, page_matrix)

        candidates.append(
            {
                "image":               crop,
                "bbox_px":             bbox_px,
                "bbox_pdf":            bbox_pdf,
                "score":               score,
                "source":              "page_contour",
                "xref":                None,
                "multi_structure_flag": False,
            }
        )

    if candidates:
        logger.info(f"  Vector scan: {len(candidates)} additional structure(s) found")
    return candidates
