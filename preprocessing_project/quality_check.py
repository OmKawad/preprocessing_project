"""
quality_check.py
-----------------
First gate in the pipeline. Every raw image is scored on three things
before anything else touches it:

    1. Resolution   -> is the photo even big enough to be useful?
    2. Brightness   -> is it too dark / too washed out to see a defect in?
    3. Blur         -> is it in focus? (Laplacian variance method)

Images that fail any check are rejected and copied, unmodified, into
dataset_processed/rejected_images/ instead of being processed further.
Nothing here decides whether a PART is defective — this is purely a photo
quality gate, run before we even look at the part.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageOps

import config

# Register the HEIC/HEIF opener with Pillow once, at import time. Every
# other module (main.py included) loads images through load_image_bgr()
# below, so registering it here makes HEIC/HEIF a first-class input
# format everywhere in the pipeline, automatically.
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    _HEIF_AVAILABLE = True
except ImportError:
    _HEIF_AVAILABLE = False

_HEIC_EXTS = (".heic", ".heif")


def compute_brightness(gray: np.ndarray) -> float:
    """Mean pixel intensity of a grayscale image, 0-255."""
    return float(np.mean(gray))


def compute_blur_score(gray: np.ndarray) -> float:
    """
    Laplacian variance: the standard, fast blur-detection heuristic.
    A sharp, in-focus image has a lot of high-frequency edge content, so
    the variance of its Laplacian is high. A blurry image is dominated by
    smooth gradients, so the variance is low.

    Raw Laplacian variance scales with resolution (more pixels -> more
    raw high-frequency content) even at identical true sharpness, so a
    12MP and a 48MP shot of an equally sharp part would score very
    differently against one fixed threshold. We normalize by resizing a
    copy of the image so its longer side is config.BLUR_CHECK_MAX_DIM
    before scoring, making BLUR_THRESHOLD mean the same thing regardless
    of what resolution each phone shoots at.
    """
    h, w = gray.shape[:2]
    long_side = max(h, w)
    if long_side > config.BLUR_CHECK_MAX_DIM:
        scale = config.BLUR_CHECK_MAX_DIM / long_side
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def load_image_bgr(path: str):
    """
    Load an image as BGR uint8 (OpenCV's native convention — used
    consistently by every module in this pipeline).

    Every format (.jpg/.jpeg/.png/.bmp AND .heic/.heif) is decoded
    through Pillow rather than splitting HEIC off into its own code
    path. Two reasons:

    1. EXIF orientation: phones write "this photo is rotated 90/180/270"
       as EXIF metadata instead of actually rotating the pixel data.
       cv2.imread ignores this. An unrotated photo silently breaks part
       detection (crop_part's bounding box ends up sideways), the
       square/letterbox resize, and patch (x, y) coordinates recorded in
       patch_index.csv. Routing every format through
       PIL.ImageOps.exif_transpose() fixes this once, consistently, for
       every input format instead of only HEIC.
    2. One code path instead of two means "improve loading" only has to
       happen in one place.

    Returns None (does not raise) if the file is missing, corrupt, or an
    unsupported format — the caller treats that as an automatic quality-
    check failure rather than crashing the whole batch run over one file.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in _HEIC_EXTS and not _HEIF_AVAILABLE:
        print(f"  [WARN] {path}: HEIC/HEIF file but pillow-heif is not "
              f"installed. Run: pip install pillow-heif")
        return None

    try:
        pil_img = Image.open(path)
        pil_img = ImageOps.exif_transpose(pil_img)  # apply, then strip, EXIF rotation
        pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"  [WARN] {path}: could not decode image file ({e})")
        return None


def validate_image(path: str) -> dict:
    """
    Run all quality checks on a single image file.

    Returns a dict:
        {
          'passed': bool,
          'reason': str or None,       # why it failed, if it did
          'width': int, 'height': int,
          'brightness': float,
          'blur_score': float,
        }
    All numeric fields are still filled in even on failure where possible,
    so the CSV report has useful data for every image, not just the ones
    that passed.
    """
    result = {
        "passed": False,
        "reason": None,
        "width": None,
        "height": None,
        "brightness": None,
        "blur_score": None,
    }

    img_bgr = load_image_bgr(path)
    if img_bgr is None:
        result["reason"] = "Could not read file (missing, corrupt, or unsupported format)"
        return result

    h, w = img_bgr.shape[:2]
    result["width"], result["height"] = w, h

    if w < config.MIN_WIDTH or h < config.MIN_HEIGHT:
        result["reason"] = (
            f"Resolution too low ({w}x{h}); minimum is "
            f"{config.MIN_WIDTH}x{config.MIN_HEIGHT}"
        )
        # still compute brightness/blur below for reporting purposes

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = compute_brightness(gray)
    blur_score = compute_blur_score(gray)
    result["brightness"] = brightness
    result["blur_score"] = blur_score

    if result["reason"] is not None:
        return result  # already failed on resolution

    if brightness < config.MIN_BRIGHTNESS:
        result["reason"] = (
            f"Image too dark (mean brightness {brightness:.1f} < "
            f"{config.MIN_BRIGHTNESS})"
        )
        return result

    if brightness > config.MAX_BRIGHTNESS:
        result["reason"] = (
            f"Image overexposed (mean brightness {brightness:.1f} > "
            f"{config.MAX_BRIGHTNESS})"
        )
        return result

    if blur_score < config.BLUR_THRESHOLD:
        result["reason"] = (
            f"Image too blurry (Laplacian variance {blur_score:.1f} < "
            f"{config.BLUR_THRESHOLD})"
        )
        return result

    result["passed"] = True
    return result


def save_rejected_copy(path: str, dest_dir: str = config.REJECTED_DIR) -> str:
    """
    Copy a rejected image, byte-for-byte and unmodified, into the
    rejected_images folder so a human can review why it was thrown out.
    Returns the destination path.
    """
    import shutil
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, os.path.basename(path))
    shutil.copy2(path, dest_path)
    return dest_path
