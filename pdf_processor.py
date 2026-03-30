"""
pdf_processor.py
----------------
Open PDFs with PyMuPDF, render pages as high-resolution images,
and extract embedded image XObjects with their bounding boxes.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image
from loguru import logger

import config


def open_pdf(pdf_path: str) -> fitz.Document:
    """Open a PDF file. Raises FileNotFoundError or fitz.FileDataError on failure."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc = fitz.open(str(path))
    logger.debug(f"Opened PDF: {path.name}  ({doc.page_count} pages)")
    return doc


def render_page_as_image(
    doc: fitz.Document,
    page_num: int,
    dpi: int = config.PAGE_RENDER_DPI,
) -> tuple[Image.Image, fitz.Matrix]:
    """
    Render a page (0-indexed) as a PIL RGB image at the given DPI.

    Returns (pil_image, transform_matrix).
    The matrix maps PDF-point coordinates → pixel coordinates and is
    needed by spatial_matcher to convert bbox spaces consistently.
    """
    page = doc[page_num]
    zoom = dpi / 72.0          # PyMuPDF default is 72 DPI
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
    img = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
    logger.debug(
        f"  Page {page_num + 1}: rendered at {dpi} DPI → {img.size[0]}×{img.size[1]} px"
    )
    return img, matrix


def extract_embedded_images(
    doc: fitz.Document,
    page_num: int,
) -> list[dict]:
    """
    Extract image XObjects embedded in a page (recursively through Form XObjects).

    Returns a list of dicts:
      {
        "xref":         int,          # PyMuPDF xref (unique image identifier)
        "bbox_pdf":     fitz.Rect,    # Bounding box in PDF points (top-left origin)
        "image_bytes":  bytes,        # Raw image bytes (JPEG / PNG etc.)
        "width_px":     int,
        "height_px":    int,
        "colorspace":   str,
      }

    Deduplicates by xref so the same image isn't returned multiple times
    even if it appears in nested Form XObjects.
    """
    page = doc[page_num]
    seen_xrefs: set[int] = set()
    results: list[dict] = []

    # get_images(full=True) recursively walks Form XObjects
    for img_info in page.get_images(full=True):
        xref = img_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        # get_image_rects returns a list of Rect objects for each placement of this image.
        # Use the first (usually only) placement. Skip images with no placement rect.
        try:
            rects = page.get_image_rects(img_info, transform=True)
        except Exception:
            rects = []

        if not rects:
            continue

        # get_image_rects(transform=True) returns list of (Rect, Matrix) tuples
        first = rects[0]
        bbox = first[0] if isinstance(first, tuple) else first
        if not isinstance(bbox, fitz.Rect):
            bbox = fitz.Rect(bbox)
        if bbox.is_empty or bbox.width <= 0 or bbox.height <= 0:
            continue

        # Extract raw image bytes
        try:
            base_image = doc.extract_image(xref)
        except Exception as exc:
            logger.warning(f"  Could not extract xref {xref}: {exc}")
            continue

        results.append(
            {
                "xref": xref,
                "bbox_pdf": bbox,
                "image_bytes": base_image["image"],
                "width_px": base_image["width"],
                "height_px": base_image["height"],
                "colorspace": base_image.get("colorspace", "unknown"),
            }
        )

    logger.debug(
        f"  Page {page_num + 1}: found {len(results)} unique embedded images"
    )
    return results


def image_bytes_to_pil(image_bytes: bytes) -> Optional[Image.Image]:
    """Convert raw image bytes to a PIL Image. Returns None on failure."""
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        logger.warning(f"  Could not decode image bytes: {exc}")
        return None


def bbox_pdf_to_pixels(
    bbox_pdf: fitz.Rect,
    matrix: fitz.Matrix,
) -> tuple[int, int, int, int]:
    """
    Convert a PDF-point bounding box to pixel coordinates using the render matrix.
    Returns (left, top, right, bottom) in integer pixels.
    """
    transformed = bbox_pdf * matrix
    return (
        int(transformed.x0),
        int(transformed.y0),
        int(transformed.x1),
        int(transformed.y1),
    )


def bbox_pixels_to_pdf(
    bbox_px: tuple[int, int, int, int],
    matrix: fitz.Matrix,
) -> fitz.Rect:
    """
    Inverse of bbox_pdf_to_pixels: convert pixel coordinates back to PDF points.
    Uses the inverse of the render matrix.
    """
    inv = ~matrix
    p0 = fitz.Point(bbox_px[0], bbox_px[1]) * inv
    p1 = fitz.Point(bbox_px[2], bbox_px[3]) * inv
    return fitz.Rect(p0, p1)


def get_page_count(doc: fitz.Document) -> int:
    return doc.page_count


def get_page_rect(doc: fitz.Document, page_num: int) -> fitz.Rect:
    """Return the page bounding rectangle in PDF points."""
    return doc[page_num].rect
