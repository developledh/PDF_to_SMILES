"""
smiles_converter.py
-------------------
Convert chemical structure images to SMILES strings.

Primary:  MolScribe  (PyTorch, MPS on Apple Silicon)
Fallback: DECIMER    (TensorFlow — optional, loaded lazily)
"""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import os

import numpy as np
from PIL import Image
from loguru import logger

import config


# ─── Image preprocessing ─────────────────────────────────────────────────────

def preprocess_structure_image(image: Image.Image) -> Image.Image:
    """
    Prepare a structure image for MolScribe / DECIMER:
    - Convert to RGB (remove alpha, replace with white)
    - Auto-crop to the bounding box of non-white content (+ 5% padding)
    """
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        image = bg
    elif image.mode != "RGB":
        image = image.convert("RGB")

    # Auto-crop: find bounding box of non-white pixels
    arr = np.array(image)
    non_white = np.any(arr < 240, axis=2)
    rows = np.any(non_white, axis=1)
    cols = np.any(non_white, axis=0)

    if not rows.any():
        return image  # entirely white — return as-is

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    h, w = arr.shape[:2]
    pad_r = max(1, int((rmax - rmin) * 0.05))
    pad_c = max(1, int((cmax - cmin) * 0.05))

    rmin = max(0, rmin - pad_r)
    rmax = min(h - 1, rmax + pad_r)
    cmin = max(0, cmin - pad_c)
    cmax = min(w - 1, cmax + pad_c)

    return image.crop((cmin, rmin, cmax + 1, rmax + 1))


# ─── MolScribe ───────────────────────────────────────────────────────────────

def load_molscribe(device: Optional[str] = None) -> Any:
    """
    Load the MolScribe model once at startup.
    device: "mps" | "cpu" | None (auto-detect)
    Model weights are auto-downloaded from HuggingFace on first use.
    Returns MolScribe instance, or None if import fails.
    """
    if device is None:
        device = config.DEVICE

    try:
        import torch
        from molscribe import MolScribe  # type: ignore

        # Verify MPS is available; fall back to CPU if not
        if device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS not available — using CPU for MolScribe")
            device = "cpu"

        # Resolve model checkpoint path
        ckpt_path = os.path.join(config.MODELS_DIR, "molscribe", "swin_base_char_aux_1m.pth")
        if not os.path.exists(ckpt_path):
            logger.info("Model not found locally — downloading from HuggingFace…")
            from huggingface_hub import hf_hub_download
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            ckpt_path = hf_hub_download(
                repo_id="yujieq/MolScribe",
                filename="swin_base_char_aux_1m.pth",
                local_dir=os.path.join(config.MODELS_DIR, "molscribe"),
            )

        logger.info(f"Loading MolScribe on {device} …")
        model = MolScribe(ckpt_path, device=torch.device(device))
        logger.info("MolScribe loaded.")
        return model

    except ImportError as exc:
        logger.error(f"molscribe not installed: {exc}")
        return None
    except Exception as exc:
        logger.error(f"Failed to load MolScribe: {exc}")
        if device == "mps":
            logger.warning("Retrying MolScribe on CPU …")
            return load_molscribe(device="cpu")
        return None


def image_to_smiles_molscribe(
    model: Any,
    image: Image.Image,
) -> dict:
    """
    Run MolScribe inference on a preprocessed PIL image.

    Returns:
      { "smiles": str, "confidence": float, "method": "molscribe" }
    """
    empty = {"smiles": "", "confidence": 0.0, "method": "molscribe"}
    if model is None:
        return empty

    try:
        # MolScribe expects a numpy array (H, W, C) in BGR or RGB format
        img_array = np.array(image)
        result = model.predict_image(img_array)
        smiles = result.get("smiles", "")
        # MolScribe returns per-atom scores; use mean as overall confidence
        atom_scores = result.get("atom_scores", [])
        confidence = float(np.mean(atom_scores)) if atom_scores else 0.5
        return {"smiles": smiles, "confidence": confidence, "method": "molscribe"}
    except Exception as exc:
        logger.warning(f"MolScribe inference error: {exc}")
        return empty


# ─── DECIMER (optional fallback) ─────────────────────────────────────────────

_decimer_predictor = None          # lazy singleton
_decimer_available: Optional[bool] = None


def _check_decimer() -> bool:
    global _decimer_available
    if _decimer_available is None:
        try:
            import DECIMER  # type: ignore  # noqa: F401
            _decimer_available = True
        except ImportError:
            _decimer_available = False
            logger.debug("DECIMER not installed — fallback disabled")
    return _decimer_available


def load_decimer() -> Any:
    """
    Lazily load the DECIMER predictor.
    Returns the DECIMER module (function-based API) or None.
    """
    global _decimer_predictor
    if _decimer_predictor is not None:
        return _decimer_predictor
    if not _check_decimer():
        return None

    try:
        import DECIMER  # type: ignore
        _decimer_predictor = DECIMER
        logger.info("DECIMER loaded.")
        return _decimer_predictor
    except Exception as exc:
        logger.error(f"Failed to load DECIMER: {exc}")
        return None


def image_to_smiles_decimer(
    predictor: Any,
    image: Image.Image,
) -> dict:
    """
    Run DECIMER on a PIL image.
    Saves image to a temp file (DECIMER API takes a file path).
    """
    empty = {"smiles": "", "confidence": 0.0, "method": "decimer"}
    if predictor is None:
        return empty

    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            image.save(tmp_path, format="PNG")

        smiles = predictor.predict_SMILES(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)
        confidence = 0.5 if smiles else 0.0   # DECIMER doesn't expose a confidence score
        return {"smiles": smiles or "", "confidence": confidence, "method": "decimer"}
    except Exception as exc:
        logger.warning(f"DECIMER inference error: {exc}")
        return empty


# ─── Unified entry point ─────────────────────────────────────────────────────

def convert_structure_to_smiles(
    molscribe_model: Any,
    image: Image.Image,
    skip_decimer: bool = False,
    min_confidence: float = config.MIN_CONFIDENCE_ACCEPT,
) -> dict:
    """
    Convert a chemical structure image to SMILES.

    Pipeline:
    1. Preprocess image
    2. Try MolScribe
    3. If result is empty or confidence < min_confidence → try DECIMER (unless skipped)
    4. Return best result or {"method": "failed", ...}

    Returns:
      {
        "smiles":      str,
        "confidence":  float,
        "method":      "molscribe" | "decimer" | "failed",
      }
    """
    processed = preprocess_structure_image(image)

    # -- MolScribe --
    ms_result = image_to_smiles_molscribe(molscribe_model, processed)
    if ms_result["smiles"] and ms_result["confidence"] >= min_confidence:
        logger.debug(
            f"    MolScribe: {ms_result['smiles'][:60]}… conf={ms_result['confidence']:.2f}"
        )
        return ms_result

    # -- DECIMER fallback --
    if not skip_decimer:
        predictor = load_decimer()
        if predictor is not None:
            dec_result = image_to_smiles_decimer(predictor, processed)
            if dec_result["smiles"]:
                logger.debug(
                    f"    DECIMER: {dec_result['smiles'][:60]}… conf={dec_result['confidence']:.2f}"
                )
                # If MolScribe gave something with lower confidence, compare
                if not ms_result["smiles"] or dec_result["confidence"] > ms_result["confidence"]:
                    return dec_result

    # Return MolScribe result even if low confidence (better than nothing)
    if ms_result["smiles"]:
        logger.debug(
            f"    Low-conf MolScribe: {ms_result['smiles'][:60]}… conf={ms_result['confidence']:.2f}"
        )
        return ms_result

    logger.debug("    No SMILES produced — method=failed")
    return {"smiles": "", "confidence": 0.0, "method": "failed"}
