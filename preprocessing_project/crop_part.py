"""
crop_part.py
------------
Automatically finds the part in a raw mobile-camera photo and crops down
to just that region, removing background clutter (workbench, hands,
shadows, other parts, etc.) before the rest of the pipeline runs.

Approach: edge-based contour detection rather than a fixed brightness
threshold. Mobile photos of metal parts have background that can be
lighter OR darker than the part depending on the shot, so a simple
"threshold and keep the bright/dark region" approach breaks down easily.
Edges are more reliable: find strong edges (Canny), morphologically close
them into solid blobs, then take the largest resulting contour as "the
part". This works regardless of which side (part or background) is
lighter.

If no confident part contour can be found, the function falls back to
returning the original, uncropped image and reports success=False so the
caller can log it — the pipeline keeps going rather than crashing or
silently producing a bad crop.
"""

import cv2
import numpy as np

import config


def _auto_canny_thresholds(gray: np.ndarray):
    """
    Median-based "auto Canny" (Rosebrock method): derive low/high
    thresholds from the image's own median intensity instead of using one
    fixed pair for every photo. A cluttered / uneven / low-contrast
    background needs different edge sensitivity than a clean, high-
    contrast one — a fixed threshold either lets background clutter get
    picked up as "the part" or misses a faint part outline entirely.
    Falls back to config.CROP_CANNY_LOW/HIGH if CROP_CANNY_AUTO is off.
    """
    if not config.CROP_CANNY_AUTO:
        return config.CROP_CANNY_LOW, config.CROP_CANNY_HIGH
    v = float(np.median(gray))
    sigma = config.CROP_CANNY_SIGMA
    low = int(max(0, (1.0 - sigma) * v))
    high = int(min(255, (1.0 + sigma) * v))
    if high <= low:
        high = low + 1
    return low, high


def _downscale_for_detection(img_bgr: np.ndarray, max_dim: int):
    """
    Return (small_img, scale) where small_img is img_bgr resized so its
    longer side is max_dim (never upscaled), and scale is the factor to
    multiply small_img coordinates by to get back to img_bgr coordinates.

    Detection (edge/contour finding, GrabCut) doesn't need full camera
    resolution to locate a bounding box — running it on a small copy is
    what keeps crop_to_part() fast and low-memory regardless of how many
    megapixels the source photo is. The actual crop is still taken from
    the full-resolution original (see crop_to_part), so no detail is
    lost in the final output — only the disposable detection step is
    downscaled.
    """
    h_img, w_img = img_bgr.shape[:2]
    long_side = max(h_img, w_img)
    if long_side <= max_dim:
        return img_bgr, 1.0
    scale = max_dim / long_side
    small = cv2.resize(img_bgr, (max(1, round(w_img * scale)), max(1, round(h_img * scale))),
                        interpolation=cv2.INTER_AREA)
    return small, 1.0 / scale


def detect_part_bbox(img_bgr: np.ndarray):
    """
    Find the bounding box of the most likely "part" region in the image.

    Returns (x, y, w, h, success: bool).
    success=False means no sufficiently large contour was found and the
    returned bbox is just the full image.
    """
    h_img, w_img = img_bgr.shape[:2]
    image_area = h_img * w_img

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    low, high = _auto_canny_thresholds(blurred)
    edges = cv2.Canny(blurred, low, high)

    # Morphological closing: dilate then erode (via dilate + findContours on
    # the dilated map) to bridge small gaps in the edge outline so the part
    # forms one connected contour instead of many fragments. A cluttered
    # background often fragments the part's outline into several pieces
    # (shadows, specular highlights, busy textures splitting the edge) —
    # a slightly larger kernel/iteration count than a clean-background
    # case needs helps bridge those gaps into one solid blob.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, config.CROP_DILATE_KERNEL)
    closed = cv2.dilate(edges, kernel, iterations=config.CROP_DILATE_ITER)
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 0, 0, w_img, h_img, False

    # Consider only contours large enough to plausibly be "the part", then
    # pick the most solid/rectangular one among them (solidity = contour
    # area / bounding-box area). On a busy background, the single largest
    # contour by raw area is sometimes a stretch of background clutter
    # rather than the part itself; filtering by solidity first makes the
    # choice more robust than area alone.
    candidates = [c for c in contours if cv2.contourArea(c) >= config.MIN_CONTOUR_AREA_RATIO * image_area]
    if not candidates:
        return 0, 0, w_img, h_img, False

    def _solidity(c):
        area = cv2.contourArea(c)
        _, _, cw, ch = cv2.boundingRect(c)
        bbox_area = max(cw * ch, 1)
        return area / bbox_area

    largest = max(candidates, key=lambda c: cv2.contourArea(c) * (0.5 + 0.5 * _solidity(c)))
    x, y, w, h = cv2.boundingRect(largest)
    return x, y, w, h, True


def _refine_with_grabcut(img_bgr: np.ndarray, bbox):
    """
    Tighten a bounding box into a real foreground mask with GrabCut,
    seeded from the contour bbox (grown slightly so GrabCut has some
    background context to learn from). This mainly helps on cluttered
    backgrounds where the edge-contour bbox is a decent-but-loose
    rectangle that still includes background in the corners — GrabCut
    pulls the crop in to the actual part pixels.

    Returns (x, y, w, h, mask):
      - (x, y, w, h): tightened bbox, or the original bbox unchanged if
        GrabCut fails or produces a degenerate (near-empty / near-full)
        mask.
      - mask: uint8 0/255 foreground mask the same size as img_bgr, or
        None if GrabCut failed/was degenerate (bbox is still valid in
        that case, just without pixel-level background info).
    """
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = bbox

    # Give GrabCut a little breathing room around the contour bbox.
    margin = int(0.08 * max(w, h))
    gx0 = max(0, x - margin)
    gy0 = max(0, y - margin)
    gx1 = min(w_img, x + w + margin)
    gy1 = min(h_img, y + h + margin)
    rect = (gx0, gy0, gx1 - gx0, gy1 - gy0)

    if rect[2] < 10 or rect[3] < 10:
        return x, y, w, h, None

    try:
        mask = np.zeros((h_img, w_img), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model,
                    config.CROP_GRABCUT_ITER, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return x, y, w, h, None

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg_area = int(fg_mask.sum())
    rect_area = rect[2] * rect[3]

    # Degenerate result: GrabCut decided almost nothing (or almost
    # everything) is foreground -> don't trust it, keep the contour bbox.
    if fg_area < 0.05 * rect_area or fg_area > 0.98 * rect_area:
        return x, y, w, h, None

    ys, xs = np.where(fg_mask > 0)
    nx0, nx1 = int(xs.min()), int(xs.max())
    ny0, ny1 = int(ys.min()), int(ys.max())
    return nx0, ny0, nx1 - nx0 + 1, ny1 - ny0 + 1, fg_mask * 255


def _erase_background(img_bgr: np.ndarray, mask: np.ndarray,
                       fill_color=config.CROP_BG_FILL_COLOR,
                       feather_px: float = config.CROP_MASK_FEATHER_PX) -> np.ndarray:
    """
    Replace everything outside `mask` (uint8 0/255, same H,W as img_bgr)
    with a flat neutral fill. The mask edge is feathered (Gaussian blur)
    before use so the part/background boundary fades smoothly rather
    than leaving one hard artificial edge sitting exactly on the part's
    silhouette in every downstream edge channel.
    """
    if feather_px and feather_px > 0:
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), feather_px)
        alpha = np.clip(alpha, 0, 255)
    else:
        alpha = mask.astype(np.float32)
    alpha = (alpha / 255.0)[:, :, None]

    fill = np.array(fill_color, dtype=np.float32).reshape(1, 1, 3)
    out = img_bgr.astype(np.float32) * alpha + fill * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def crop_to_part(img_bgr: np.ndarray, padding: int = config.CROP_PADDING):
    """
    Detect and crop to the part region, with a padding margin kept around
    it so we don't slice through the edge of the part itself.

    Detection (edge-contour + GrabCut) runs on a small downscaled copy of
    the image (config.CROP_DETECT_MAX_DIM) — this is what actually finds
    the bounding box — and the resulting coordinates are then scaled back
    up to full resolution. The final crop is always sliced out of the
    ORIGINAL full-resolution img_bgr, so the output keeps every pixel of
    native camera detail; only the (disposable) search for where to crop
    was done cheaply. This is what keeps a batch run from stalling for
    40-50+ seconds and multiple GB of RAM per photo (and getting killed
    by the OS) on typical 12MP+ mobile photos.

    If config.CROP_ERASE_BACKGROUND is on and GrabCut produced a usable
    mask, background pixels inside the crop are also replaced with a
    flat neutral fill (see _erase_background) — not just cropped out at
    the rectangle level, but actually erased wherever they still show up
    inside that rectangle (e.g. the corners of a non-rectangular part).

    Returns (cropped_img_bgr, bbox, success: bool, fg_mask):
      - fg_mask: uint8 0/255 array the same H,W as cropped_img_bgr
        marking part(255)/background(0) pixels, or None if no mask was
        available (GrabCut off, failed, or detection itself failed).
    On detection failure, cropped_img_bgr == img_bgr unchanged and
    fg_mask is None.
    """
    h_img, w_img = img_bgr.shape[:2]

    small_bgr, inv_scale = _downscale_for_detection(img_bgr, config.CROP_DETECT_MAX_DIM)
    x, y, w, h, success = detect_part_bbox(small_bgr)

    if not success:
        return img_bgr, (0, 0, w_img, h_img), False, None

    mask_small = None
    if config.CROP_USE_GRABCUT_REFINE:
        x, y, w, h, mask_small = _refine_with_grabcut(small_bgr, (x, y, w, h))

    # Scale the bbox found on the small copy back up to full-res coords.
    x, y, w, h = (round(x * inv_scale), round(y * inv_scale),
                  round(w * inv_scale), round(h * inv_scale))

    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(w_img, x + w + padding)
    y1 = min(h_img, y + h + padding)

    cropped = img_bgr[y0:y1, x0:x1]

    # Sanity check: a degenerate crop (near-zero area) is worse than no
    # crop at all — fall back to the full image rather than ship a
    # near-empty image downstream.
    if cropped.size == 0 or cropped.shape[0] < 20 or cropped.shape[1] < 20:
        return img_bgr, (0, 0, w_img, h_img), False, None

    fg_mask = None
    if mask_small is not None:
        # Upscale the small-copy mask to full image resolution, then crop
        # out the same region as `cropped` so the two stay pixel-aligned.
        mask_full = cv2.resize(mask_small, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
        fg_mask = mask_full[y0:y1, x0:x1]
        if config.CROP_ERASE_BACKGROUND:
            cropped = _erase_background(cropped, fg_mask)

    return cropped, (x0, y0, x1 - x0, y1 - y0), True, fg_mask
