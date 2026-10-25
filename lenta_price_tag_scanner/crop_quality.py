"""Conservative image transforms and measurable crop quality, without generated pixels."""

import cv2
import numpy as np
from PIL import Image

from .constants import CROP_QUALITY_DEFAULTS


def quality(image, options=None):
    options = {**CROP_QUALITY_DEFAULTS, **(options or {})}
    pixels = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    # Fixed short side keeps sharpness scores comparable between crop sizes.
    ratio = options["short_side"] / min(gray.shape)
    normalized = cv2.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return dict(
        min_side=min(gray.shape),
        sharpness=float(cv2.Laplacian(normalized, cv2.CV_64F).var()),
        contrast=float(gray.std()),
        white_fraction=float((gray > options["white_threshold"]).mean()),
        black_fraction=float((gray < options["black_threshold"]).mean()),
    )


def rejection_reasons(values, cfg):
    reasons = []
    for field, threshold in [
        ("min_side", cfg.min_side),
        ("sharpness", cfg.min_sharpness),
        ("contrast", cfg.min_contrast),
    ]:
        if values[field] < threshold:
            reasons.append(field)
    if max(values["white_fraction"], values["black_fraction"]) > cfg.max_flat_fraction:
        reasons.append("exposure")
    return reasons
