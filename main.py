"""
main.py
-------
Orchestrate the full PDF → SMILES / HOMO / LUMO extraction pipeline.

Usage:
  python main.py [options]

Options:
  --pdf-dir    PATH     Folder containing input PDFs   [default: config.PDF_DIR]
  --output     PATH     Output CSV path                [default: config.RESULTS_CSV]
  --device     STR      "mps" | "cpu"                  [default: config.DEVICE]
  --skip-decimer        Disable DECIMER fallback (faster start-up)
  --no-cache            Ignore existing OCR cache
  --min-conf   FLOAT    Min SMILES confidence to keep   [default: 0.0 = keep all]
  --verbose             Enable DEBUG-level logging
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger
from tqdm import tqdm

import config
import claude_extractor
import csv_exporter
import ocr_extractor
import pdf_processor
import smiles_converter
import smiles_validator
import spatial_matcher
import structure_detector


# ─── Per-page processing ─────────────────────────────────────────────────────

def process_page(
    doc,
    pdf_path: str,
    page_num: int,               # 0-indexed
    molscribe_model,
    skip_decimer: bool,
    use_cache: bool,
    min_conf: float,
    global_hl_db: dict | None = None,
) -> list[dict]:
    """
    Run the full pipeline for one page.
    Returns a list of record dicts ready for csv_exporter.build_record().
    """
    pdf_stem = Path(pdf_path).stem
    records: list[dict] = []

    logger.info(f"  Page {page_num + 1} …")

    # 1. Render page at high DPI
    page_image, matrix = pdf_processor.render_page_as_image(doc, page_num)

    # 2. OCR (with cache)
    ocr_lines = None
    if use_cache:
        cached = ocr_extractor.load_ocr_cache(pdf_stem, page_num)
        if cached is not None:
            ocr_lines = ocr_extractor.deserialise_cached_lines(cached)

    if ocr_lines is None:
        word_tokens = ocr_extractor.ocr_page_image(page_image)
        ocr_lines   = ocr_extractor.ocr_page_to_lines(word_tokens)
        ocr_extractor.save_ocr_cache(pdf_stem, page_num, ocr_lines)

    # 3. pdfplumber tables (best-effort; empty for scanned PDFs)
    tables = ocr_extractor.extract_tables_pdfplumber(pdf_path, page_num)

    # 4. Detect chemical structures
    embedded_images = pdf_processor.extract_embedded_images(doc, page_num)
    page_rect = pdf_processor.get_page_rect(doc, page_num)
    structures = structure_detector.detect_structures_on_page(
        page_image, embedded_images, matrix, page_rect=page_rect
    )

    if not structures:
        logger.debug(f"    No structures detected on page {page_num + 1}")
        return records

    # 5. Per-structure: SMILES + name + HOMO/LUMO
    raw_matches: list[tuple[dict, dict]] = []
    for struct in structures:
        # SMILES conversion
        smiles_result = smiles_converter.convert_structure_to_smiles(
            molscribe_model,
            struct["image"],
            skip_decimer=skip_decimer,
            min_confidence=min_conf,
        )

        # SMILES validation
        validation = smiles_validator.validate_smiles(smiles_result["smiles"])

        # Name matching
        name_match = spatial_matcher.match_structure_to_name(struct, ocr_lines)

        # HOMO/LUMO: 4-tier extraction
        # Tier 1: same-page pdfplumber table
        hl_table = spatial_matcher.match_homo_lumo_from_tables(
            tables, name_match.get("molecule_name")
        )
        # Tier 2: same-page OCR text (spatial proximity)
        hl_text = spatial_matcher.extract_homo_lumo_from_lines(
            ocr_lines, struct["bbox_px"]
        )
        # Tier 3: global DB (pdfplumber + Claude table scan across entire PDF)
        hl_global = _lookup_homo_lumo(global_hl_db or {}, name_match.get("molecule_name"))

        homo = (hl_table["homo"] or hl_text["homo"] or hl_global["homo"])
        lumo = (hl_table["lumo"] or hl_text["lumo"] or hl_global["lumo"])
        homo_source = hl_table["homo_source"] or hl_text["homo_source"] or hl_global["homo_source"]
        lumo_source = hl_table["lumo_source"] or hl_text["lumo_source"] or hl_global["lumo_source"]

        # Tier 4: Claude per-structure vision (last resort, same-page image)
        if (homo is None or lumo is None) and config.CLAUDE_VISION_ENABLED:
            if claude_extractor.is_available():
                hl_claude = claude_extractor.extract_homo_lumo_claude(
                    page_image,
                    molecule_name=name_match.get("molecule_name"),
                )
                if homo is None and hl_claude["homo"] is not None:
                    homo = hl_claude["homo"]
                    homo_source = hl_claude["homo_source"]
                if lumo is None and hl_claude["lumo"] is not None:
                    lumo = hl_claude["lumo"]
                    lumo_source = hl_claude["lumo_source"]

        # Plausibility check
        plausibility = smiles_validator.estimate_homo_lumo_plausibility(
            validation["canonical_smiles"], homo, lumo
        )

        combined = {
            "struct":      struct,
            "smiles_result":   smiles_result,
            "validation":      validation,
            "name_match":      name_match,
            "homo":            homo,
            "lumo":            lumo,
            "homo_source":     homo_source,
            "lumo_source":     lumo_source,
            "plausibility":    plausibility,
        }
        raw_matches.append((struct, combined))

    # 6. Resolve name conflicts (two structures claiming the same label)
    # Build list of (struct, name_match) pairs for conflict resolver
    name_pairs = [(s, m["name_match"]) for s, m in raw_matches]
    resolved_names = spatial_matcher.resolve_name_conflicts(name_pairs)

    # 7. Build records
    for (struct, combined), (_, resolved_name) in zip(raw_matches, resolved_names):
        combined["name_match"] = resolved_name  # use conflict-resolved name

        record = csv_exporter.build_record(
            pdf_path          = pdf_path,
            page_num          = page_num + 1,   # 1-indexed in output
            structure_score   = struct["score"],
            multi_structure_flag = struct["multi_structure_flag"],
            raw_smiles        = combined["smiles_result"]["smiles"],
            confidence_smiles = combined["smiles_result"]["confidence"],
            smiles_method     = combined["smiles_result"]["method"],
            valid_smiles      = combined["validation"]["valid"],
            canonical_smiles  = combined["validation"]["canonical_smiles"],
            num_atoms         = combined["validation"]["num_atoms"],
            mol_weight        = combined["validation"]["mol_weight"],
            molecule_name     = resolved_name.get("molecule_name"),
            name_confidence   = resolved_name.get("name_confidence", 0.0),
            homo              = combined["homo"],
            lumo              = combined["lumo"],
            homo_source       = combined["homo_source"],
            lumo_source       = combined["lumo_source"],
            homo_lumo_plausible     = combined["plausibility"]["plausible"],
            plausibility_warnings   = combined["plausibility"]["warnings"],
        )
        records.append(record)

    return records


# ─── Per-PDF processing ───────────────────────────────────────────────────────

def build_global_homo_lumo_db(
    doc,
    pdf_path: str,
    use_cache: bool,
) -> dict[str, dict]:
    """
    Pre-pass: scan every page of the PDF for HOMO/LUMO data tables using
    pdfplumber (fast, text PDFs) and Claude Vision (fallback for image-based tables).

    Returns a dict keyed by lowercase molecule name:
      { "ndif": {"homo": -5.7, "lumo": -3.9, "homo_source": "...", ...}, ... }
    """
    db: dict[str, dict] = {}
    pdf_stem = Path(pdf_path).stem
    n_pages = pdf_processor.get_page_count(doc)
    use_claude = config.CLAUDE_VISION_ENABLED and claude_extractor.is_available()

    logger.info(f"  [Pre-pass] Scanning {n_pages} pages for HOMO/LUMO tables …")

    for pn in range(n_pages):
        # ── pdfplumber tables ──
        tables = ocr_extractor.extract_tables_pdfplumber(pdf_path, pn)
        for table in tables:
            if not table:
                continue
            header = [str(c or "").lower() for c in table[0]]
            homo_col = next((i for i, h in enumerate(header) if "homo" in h), None)
            lumo_col = next((i for i, h in enumerate(header) if "lumo" in h), None)
            name_col = next(
                (i for i, h in enumerate(header) if any(k in h for k in ["name", "compound", "molecule", "material"])),
                None,
            )
            if (homo_col is None and lumo_col is None) or name_col is None:
                continue
            for row in table[1:]:
                if name_col >= len(row):
                    continue
                name = str(row[name_col] or "").strip()
                if not name:
                    continue
                entry = db.setdefault(name.lower(), {"homo": None, "lumo": None, "homo_source": None, "lumo_source": None})
                if homo_col is not None and homo_col < len(row) and entry["homo"] is None:
                    try:
                        v = float(str(row[homo_col] or "").replace("−", "-").replace("–", "-"))
                        if config.HOMO_MIN_EV <= v <= config.HOMO_MAX_EV:
                            entry["homo"] = v
                            entry["homo_source"] = "global_table"
                    except ValueError:
                        pass
                if lumo_col is not None and lumo_col < len(row) and entry["lumo"] is None:
                    try:
                        v = float(str(row[lumo_col] or "").replace("−", "-").replace("–", "-"))
                        if config.LUMO_MIN_EV <= v <= config.LUMO_MAX_EV:
                            entry["lumo"] = v
                            entry["lumo_source"] = "global_table"
                    except ValueError:
                        pass

        # ── Claude Vision table scan ──
        if not use_claude:
            continue

        # Only scan pages where OCR mentions HOMO/LUMO keywords (cheap pre-filter)
        cached = ocr_extractor.load_ocr_cache(pdf_stem, pn)
        if cached is not None:
            page_text = " ".join(line.get("text", "") for line in cached)
        else:
            continue  # Skip pages without cached OCR to save time

        if not any(kw in page_text.upper() for kw in ["HOMO", "LUMO", "EV", "ENERGY LEVEL"]):
            continue

        page_image, _ = pdf_processor.render_page_as_image(doc, pn)
        rows = claude_extractor.extract_table_from_page_claude(page_image)
        for row in rows:
            name = row["name"].lower()
            entry = db.setdefault(name, {"homo": None, "lumo": None, "homo_source": None, "lumo_source": None})
            if entry["homo"] is None and row["homo"] is not None:
                entry["homo"] = row["homo"]
                entry["homo_source"] = "claude_table"
            if entry["lumo"] is None and row["lumo"] is not None:
                entry["lumo"] = row["lumo"]
                entry["lumo_source"] = "claude_table"

    found = sum(1 for v in db.values() if v["homo"] is not None or v["lumo"] is not None)
    logger.info(f"  [Pre-pass] Global HOMO/LUMO DB: {len(db)} entries, {found} with values")
    return db


def _lookup_homo_lumo(db: dict, molecule_name: str | None) -> dict:
    """Look up molecule in global DB. Returns empty result if not found."""
    empty = {"homo": None, "lumo": None, "homo_source": None, "lumo_source": None}
    if not molecule_name or not db:
        return empty
    key = molecule_name.strip().lower()
    if key in db:
        return db[key]
    # Fuzzy: check if key is a substring of any DB entry or vice versa
    for db_key, val in db.items():
        if key in db_key or db_key in key:
            return val
    return empty


def process_single_pdf(
    pdf_path: str,
    molscribe_model,
    skip_decimer: bool,
    use_cache: bool,
    min_conf: float,
) -> list[dict]:
    """Process all pages of one PDF. Returns list of record dicts."""
    logger.info(f"Processing: {Path(pdf_path).name}")
    records: list[dict] = []

    doc = pdf_processor.open_pdf(pdf_path)
    n_pages = pdf_processor.get_page_count(doc)

    # ── Global HOMO/LUMO pre-pass (searches entire PDF first) ──
    global_hl_db = build_global_homo_lumo_db(doc, pdf_path, use_cache)

    for page_num in range(n_pages):
        try:
            page_records = process_page(
                doc, pdf_path, page_num,
                molscribe_model, skip_decimer, use_cache, min_conf,
                global_hl_db=global_hl_db,
            )
            records.extend(page_records)
        except Exception as exc:
            logger.error(
                f"  Error on page {page_num + 1} of {Path(pdf_path).name}: {exc}",
                exc_info=True,
            )

    doc.close()
    logger.info(
        f"  → {len(records)} structure(s) extracted from {Path(pdf_path).name}"
    )
    return records


# ─── CLI entry point ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract molecule names, SMILES, HOMO, and LUMO from NFA papers (PDF)."
    )
    parser.add_argument("--pdf-dir",      default=config.PDF_DIR,    help="Folder with input PDFs")
    parser.add_argument("--output",       default=config.RESULTS_CSV, help="Output CSV path")
    parser.add_argument("--device",       default=config.DEVICE,     choices=["mps", "cpu"])
    parser.add_argument("--skip-decimer", action="store_true",        help="Disable DECIMER fallback")
    parser.add_argument("--no-cache",     action="store_true",        help="Ignore OCR cache")
    parser.add_argument("--min-conf",     type=float, default=0.0,    help="Min SMILES confidence to keep")
    parser.add_argument("--verbose",      action="store_true",        help="Debug logging")
    return parser.parse_args()


def setup_logging(verbose: bool) -> None:
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(sys.stderr, level=level, colorize=True,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    # Ensure output dirs exist
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.OCR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.IMAGES_DIR).mkdir(parents=True, exist_ok=True)

    # Collect PDFs
    pdf_dir = Path(args.pdf_dir)
    if not pdf_dir.exists():
        logger.error(f"PDF directory not found: {pdf_dir}")
        sys.exit(1)

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {pdf_dir}")
        sys.exit(0)

    logger.info(f"Found {len(pdf_files)} PDF file(s) in {pdf_dir}")

    # Load MolScribe once (expensive)
    molscribe_model = smiles_converter.load_molscribe(device=args.device)
    if molscribe_model is None:
        logger.warning(
            "MolScribe could not be loaded. "
            "SMILES conversion will use DECIMER only (if available)."
        )

    # Process all PDFs
    all_records: list[dict] = []
    for pdf_path in tqdm(pdf_files, desc="PDFs", unit="pdf"):
        try:
            records = process_single_pdf(
                str(pdf_path),
                molscribe_model,
                skip_decimer=args.skip_decimer,
                use_cache=not args.no_cache,
                min_conf=args.min_conf,
            )
            all_records.extend(records)
        except Exception as exc:
            logger.error(f"Failed to process {pdf_path.name}: {exc}", exc_info=True)

    if not all_records:
        logger.warning("No records extracted from any PDF.")
        sys.exit(0)

    # Deduplicate
    all_records = csv_exporter.deduplicate_records(all_records)

    # Export
    csv_exporter.export_csv(all_records, args.output)
    csv_exporter.print_summary(all_records)


if __name__ == "__main__":
    main()
