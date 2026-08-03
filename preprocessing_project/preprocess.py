"""
preprocess.py
-------------
The core standardization pipeline applied to every image that passes
quality_check and has been cropped by crop_part:

    Resize -> CLAHE contrast enhancement -> Grayscale -> Gaussian denoise
    -> Sobel edges -> Canny edges -> Normalize [0,1]

Every function here is pure (no file I/O, no side effects) so it's easy
to unit test and safe to reuse from main.py, patch_generator.py, and
visualization.py without surprises.

All functions operate on / return RGB (not BGR) arrays for anything
color, to keep a single consistent color convention through the rest of
the codebase (OpenCV loads as BGR; we convert once, immediately, and
never touch BGR again after that).
"""

import cv2
import numpy as np

import config


# ----------------------------------------------------------------------
# 1. RESIZE
# ----------------------------------------------------------------------
def _pad_to_stride_multiple(img: np.ndarray, stride: int, pad_color) -> np.ndarray:
    """
    Pad (never stretch/crop) up to the nearest multiple of `stride` on
    each axis, anchored top-left. This is only so extract_patches() tiles
    the image cleanly and consistently — it does NOT change pixel density
    anywhere, unlike resizing to a fixed size would. A few px of neutral
    grey padding on the bottom/right is harmless; extract_patches already
    guarantees full edge coverage on its own even without this, but
    padding keeps patch coordinates predictable/reproducible across runs.
    """
    h, w = img.shape[:2]
    new_h = max(h, ((h + stride - 1) // stride) * stride)
    new_w = max(w, ((w + stride - 1) // stride) * stride)
    if new_h == h and new_w == w:
        return img

    if img.ndim == 2:
        canvas = np.full((new_h, new_w), pad_color[0] if isinstance(pad_color, (tuple, list)) else pad_color, dtype=img.dtype)
    else:
        canvas = np.full((new_h, new_w, img.shape[2]), pad_color, dtype=img.dtype)
    canvas[:h, :w] = img
    return canvas


def _resize_and_pad(img: np.ndarray, max_dim: int, stride: int,
                     pad_value, interpolation: int) -> np.ndarray:
    h, w = img.shape[:2]
    long_side = max(h, w)

    if config.LETTERBOX_RESIZE and long_side > max_dim:
        scale = max_dim / long_side
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    return _pad_to_stride_multiple(img, stride, pad_value)


def resize_image(img: np.ndarray, max_dim: int = config.MAX_WORKING_DIM) -> np.ndarray:
    """
    Preserve native resolution — only downscale (aspect-preserving) if
    the image's longer side exceeds max_dim, which is a safety cap for
    extreme resolutions (e.g. 48MP phones), not a target size. This
    matters because forcing every photo down to one fixed size (the old
    behavior) destroys the pixel density that mm-scale burrs/rust/
    scratches need to remain visible after patching — a defect that's
    already only a few pixels wide in the original photo can shrink
    below one pixel after an aggressive downscale.

    After the (usually skipped) downscale step, the image is padded
    (never stretched) up to the nearest multiple of config.PATCH_STRIDE
    on each axis, so patch extraction tiles it cleanly. Padding never
    distorts a defect's true shape the way a stretch-to-square resize
    would (a round burr staying round matters when a model is learning
    what a defect actually looks like).

    If config.LETTERBOX_RESIZE is False, this only does the stride
    padding with no downscale cap applied at all.
    """
    return _resize_and_pad(img, max_dim, config.PATCH_STRIDE,
                            config.LETTERBOX_PAD_COLOR, cv2.INTER_AREA)


def resize_mask(mask: np.ndarray, max_dim: int = config.MAX_WORKING_DIM) -> np.ndarray:
    """
    Apply the exact same scale + stride-padding as resize_image() to a
    foreground mask (uint8 0/255), so the mask stays pixel-aligned with
    every other representation (enhanced_rgb, gray, sobel, canny,
    detail) at every stage. Two differences from resize_image, both
    because a mask is binary label data, not a photo:
      - nearest-neighbor interpolation, so no blended/anti-aliased mask
        values appear at the resize step (only the later feather blur
        in crop_part.py is meant to soften edges)
      - padded with 0 (background), not the neutral fill color, since
        the padding strip is not part of the part either
    """
    return _resize_and_pad(mask, max_dim, config.PATCH_STRIDE, 0, cv2.INTER_NEAREST)


# ----------------------------------------------------------------------
# 2. CLAHE CONTRAST ENHANCEMENT
#    Applied on the L channel of LAB color space so color information
#    (a, b channels) is untouched — only local contrast/brightness is
#    boosted. This is what makes faint burrs, rust texture, and shallow
#    scratches visible under inconsistent mobile-camera lighting.
# ----------------------------------------------------------------------
def apply_clahe(img_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_GRID,
    )
    l_eq = clahe.apply(l)

    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)


# ----------------------------------------------------------------------
# 3. GRAYSCALE CONVERSION
# ----------------------------------------------------------------------
def to_grayscale(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


# ----------------------------------------------------------------------
# 4. NOISE REDUCTION
#    Kernel size is configurable (config.GAUSSIAN_BLUR_KSIZE) since the
#    right amount of smoothing depends on how noisy your specific camera
#    sensor is — kept small by default so tiny burrs/scratches survive.
# ----------------------------------------------------------------------
def denoise(gray: np.ndarray, ksize=config.GAUSSIAN_BLUR_KSIZE) -> np.ndarray:
    return cv2.GaussianBlur(gray, ksize, 0)


# ----------------------------------------------------------------------
# 4b. UNSHARP MASKING
#     sharpened = original + amount * (original - gaussian_blur(original))
#     Run right after denoise, before edge extraction, to recover/boost
#     the very fine, low-contrast texture (tiny burrs, hairline
#     scratches, pitting) that denoise can leave looking flat — without
#     re-introducing the sensor noise denoise just removed, since the
#     sharpening mask itself is built from a much more heavily blurred
#     copy (sigma=UNSHARP_SIGMA) than the noise-scale denoise kernel.
# ----------------------------------------------------------------------
def sharpen(gray: np.ndarray,
            sigma: float = config.UNSHARP_SIGMA,
            amount: float = config.UNSHARP_AMOUNT) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    sharpened = cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# 5a. SOBEL EDGE EXTRACTION
# ----------------------------------------------------------------------
def sobel_edges(gray: np.ndarray, ksize: int = config.SOBEL_KSIZE) -> np.ndarray:
    """Combined Sobel gradient magnitude, normalized to 0-255 uint8."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype(np.uint8)


# ----------------------------------------------------------------------
# 5b. CANNY EDGE EXTRACTION
# ----------------------------------------------------------------------
def _auto_canny_thresholds(gray: np.ndarray):
    """Median-based auto-Canny thresholds — see config.CANNY_AUTO for why:
    a single fixed threshold pair is brittle across mobile photos shot
    under different lighting, either erasing faint small defects or
    turning all surface texture into "edges" depending on the shot."""
    if not config.CANNY_AUTO:
        return config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD
    v = float(np.median(gray))
    sigma = config.CANNY_SIGMA
    low = int(max(0, (1.0 - sigma) * v))
    high = int(min(255, (1.0 + sigma) * v))
    if high <= low:
        high = low + 1
    return low, high


def canny_edges(gray: np.ndarray,
                 low: int = None,
                 high: int = None) -> np.ndarray:
    """Binary edge map (0/255 uint8). Canny gives cleaner, thinner edge
    lines than Sobel — useful as a complementary signal since Sobel keeps
    gradient *magnitude* (good for texture) while Canny keeps clean
    *boundaries* (good for scratches/edge damage outlines). Thresholds
    default to per-image auto-Canny (config.CANNY_AUTO) unless explicit
    low/high values are passed in."""
    if low is None or high is None:
        low, high = _auto_canny_thresholds(gray)
    return cv2.Canny(gray, low, high)


# ----------------------------------------------------------------------
# 5c. DETAIL MAP (Difference of Gaussians) — micro-defect channel
#     See config.DOG_SIGMA1/2 for the rationale: subtracting two blur
#     levels cancels large-scale shape/shading and keeps only small-scale
#     local variation, i.e. exactly the scale a mm-size burr or shallow
#     scratch lives at. This complements Sobel/Canny rather than
#     replacing them — Sobel/Canny are edge/boundary detectors, this is a
#     blob/texture-anomaly detector, and small defects don't always
#     present as clean lines.
# ----------------------------------------------------------------------
def detail_map(gray: np.ndarray,
                sigma1: float = config.DOG_SIGMA1,
                sigma2: float = config.DOG_SIGMA2,
                gain: float = config.DETAIL_GAIN) -> np.ndarray:
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma1).astype(np.float32)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma2).astype(np.float32)
    dog = (g1 - g2) * gain + 128.0  # center at mid-grey so +/- deviations both show
    return np.clip(dog, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# 6. NORMALIZATION -> [0, 1] float32
# ----------------------------------------------------------------------
def normalize(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


# ----------------------------------------------------------------------
# FULL PIPELINE
# ----------------------------------------------------------------------
def run_pipeline(img_rgb: np.ndarray, fg_mask: np.ndarray = None) -> dict:
    """
    Runs the full standardization pipeline on an already-loaded,
    already-cropped RGB image.

    fg_mask (optional): uint8 0/255 foreground mask from crop_part.py,
    same H,W as img_rgb. If given, it's resized/padded in lockstep with
    img_rgb (see resize_mask) and returned as "fg_mask" so it stays
    pixel-aligned with every representation below for downstream
    per-patch background filtering.

    Returns a dict of every intermediate + final representation, all as
    uint8 images EXCEPT the *_normalized entries (float32 in [0,1]),
    ready to be saved to disk, patched, or visualized by other modules:

        resized_rgb          -- (size, size, 3) uint8, plain resize, no enhancement
        enhanced_rgb          -- (size, size, 3) uint8, resized + CLAHE
        gray                  -- (size, size) uint8, grayscale of enhanced_rgb
        gray_denoised         -- (size, size) uint8, gray after denoise + unsharp mask
        sobel                 -- (size, size) uint8, Sobel edge magnitude
        canny                 -- (size, size) uint8, Canny binary edges
        detail                -- (size, size) uint8, DoG micro-defect map
        fg_mask               -- (size, size) uint8 0/255, or absent if fg_mask=None
        resized_rgb_normalized     -- float32 [0,1]
        gray_denoised_normalized   -- float32 [0,1]
        sobel_normalized           -- float32 [0,1]
        canny_normalized           -- float32 [0,1]
        detail_normalized          -- float32 [0,1]
    """
    resized_rgb = resize_image(img_rgb)
    enhanced_rgb = apply_clahe(resized_rgb)

    gray = to_grayscale(enhanced_rgb)
    gray_denoised = denoise(gray)
    gray_sharp = sharpen(gray_denoised)

    # Edges + detail are extracted from the sharpened image so the fine,
    # low-contrast defect texture unsharp masking pulled back out
    # actually reaches Sobel/Canny/detail, not just the saved gray image.
    sobel = sobel_edges(gray_sharp)
    canny = canny_edges(gray_sharp)
    detail = detail_map(gray_sharp)

    result = {
        "resized_rgb": resized_rgb,
        "enhanced_rgb": enhanced_rgb,
        "gray": gray,
        "gray_denoised": gray_sharp,
        "sobel": sobel,
        "canny": canny,
        "detail": detail,
        "resized_rgb_normalized": normalize(resized_rgb),
        "gray_denoised_normalized": normalize(gray_sharp),
        "sobel_normalized": normalize(sobel),
        "canny_normalized": normalize(canny),
        "detail_normalized": normalize(detail),
    }

    if fg_mask is not None:
        result["fg_mask"] = resize_mask(fg_mask)

    return result
