"""
Central configuration constants for the PDF→SMILES pipeline.
All modules import from here — change values here to tune behaviour.
"""

import os

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PDF_DIR    = os.path.join(BASE_DIR, "pdfs")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")

IMAGES_DIR   = os.path.join(OUTPUT_DIR, "images")
OCR_CACHE_DIR = os.path.join(OUTPUT_DIR, "ocr_cache")
RESULTS_CSV  = os.path.join(OUTPUT_DIR, "results.csv")

# ─── PDF Rendering ───────────────────────────────────────────────────────────
PAGE_RENDER_DPI = 300   # High DPI for OCR quality on scanned docs

# ─── Structure Detector Thresholds ───────────────────────────────────────────
MIN_FIGURE_WIDTH_PX  = 80   # Pixels at PAGE_RENDER_DPI; below = icon/logo
MIN_FIGURE_HEIGHT_PX = 80
MIN_ASPECT_RATIO     = 0.4  # Too thin = line/border artifact
MAX_ASPECT_RATIO     = 4.0  # Too wide = table row image
MIN_WHITE_FRACTION   = 0.35  # Chemical structures have white background
MAX_WHITE_FRACTION   = 0.98  # Nearly-blank images
MIN_EDGE_FRACTION    = 0.03  # Canny edges / total pixels
MAX_EDGE_FRACTION    = 0.40
STRUCTURE_SCORE_THRESHOLD = 0.45  # Min heuristic score to classify as structure
MULTI_STRUCTURE_WIDTH_FACTOR = 1.5  # Wider than median × this → composite figure

# ─── Spatial Matching ────────────────────────────────────────────────────────
MAX_PROXIMITY_PX     = 200   # Max pixel distance for name↔structure match
HOMO_LUMO_SEARCH_PX  = 400   # Wider search radius for HOMO/LUMO values
SIDE_ZONE_PENALTY    = 1.5   # Distance weight for labels to the left/right

# Valid eV ranges for NFA molecules
HOMO_MIN_EV = -7.0
HOMO_MAX_EV = -4.0
LUMO_MIN_EV = -5.0
LUMO_MAX_EV = -2.0
MIN_BANDGAP_EV = 0.3
MAX_BANDGAP_EV = 4.0

# ─── SMILES Conversion ───────────────────────────────────────────────────────
MIN_CONFIDENCE_ACCEPT = 0.35   # Below this → try DECIMER fallback
DEVICE = "mps"                 # "mps" for Apple Silicon, "cpu" for fallback

# ─── Claude API ──────────────────────────────────────────────────────────────
# Set ANTHROPIC_API_KEY env var to enable Claude vision-based HOMO/LUMO extraction.
CLAUDE_MODEL = "claude-opus-4-6"   # Model used for vision extraction
CLAUDE_VISION_ENABLED = True       # Set False to skip Claude even if API key is set

# ─── Vector Structure Detection ──────────────────────────────────────────────
VECTOR_SCAN_ENABLED     = True    # Scan rendered page for vector-drawn structures
VECTOR_MIN_AREA_PX      = 6400    # 80×80 px minimum (≈0.7cm² at 300 DPI)
VECTOR_MAX_PAGE_FRACTION = 0.15   # Ignore regions > 15% of page area
VECTOR_DILATION_PX      = 18      # Kernel size for connecting nearby strokes
VECTOR_IOU_THRESHOLD    = 0.30    # Overlap fraction above which we skip (already found)

# ─── Deduplication ───────────────────────────────────────────────────────────
DEDUP_TANIMOTO_THRESHOLD = 0.95  # Tanimoto similarity above this = duplicate

# ─── Common NFA acronym corrections (OCR error → correct) ────────────────────
NFA_OCR_CORRECTIONS = {
    "lTlC": "ITIC",
    "lTIC": "ITIC",
    "ITIC-": "ITIC",
    "NDl": "NDI",
    "PDl": "PDI",
    "BTP-": "BTP",
    "Y 6": "Y6",
    "lT-4F": "IT-4F",
    "lT4F": "IT-4F",
}

# Substrings common in NFA molecule names (used for name likelihood scoring)
NFA_NAME_HINTS = [
    "NDI", "PDI", "ITIC", "Y6", "BTP", "IT", "DTP", "IDT",
    "BT", "IC", "IEICO", "FOIC", "COi", "SMA", "NFA",
    "Ph", "Th", "Se", "F", "Cl", "CN",
]
