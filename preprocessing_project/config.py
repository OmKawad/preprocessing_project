"""
config.py
---------
Single source of truth for every path / parameter used across the
preprocessing pipeline. Change values here instead of hunting through
every script.

This project does NOT train or run any model. It only turns raw
mobile-camera photos of automotive parts into a clean, standardized,
patch-based dataset that a future one-class anomaly detection model can
be trained on.
"""

import os

# ----------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Raw images live in ONE flat folder now: raw_dataset/*.jpg (no need to
# split into part_1/part_2/... subfolders any more). If that folder
# doesn't exist yet but the older multi-folder "dataset_raw" layout does
# (from a previous version of this project), we fall back to it so
# nothing breaks for anyone already using that layout. main.py's
# find_raw_images() supports BOTH a flat folder and part-subfolders
# transparently either way.
_RAW_DIR_CANDIDATES = ["raw_dataset", "dataset_raw"]
_existing = [d for d in _RAW_DIR_CANDIDATES if os.path.isdir(os.path.join(PROJECT_ROOT, d))]
RAW_DATASET_DIR = os.path.join(PROJECT_ROOT, _existing[0] if _existing else "raw_dataset")

OUTPUT_DIR       = os.path.join(PROJECT_ROOT, "dataset_processed")
FULL_IMAGES_DIR  = os.path.join(OUTPUT_DIR, "full_images")
GRAYSCALE_DIR    = os.path.join(OUTPUT_DIR, "grayscale")
SOBEL_DIR        = os.path.join(OUTPUT_DIR, "sobel")
CANNY_DIR        = os.path.join(OUTPUT_DIR, "canny")
DETAIL_DIR       = os.path.join(OUTPUT_DIR, "detail")
REJECTED_DIR     = os.path.join(OUTPUT_DIR, "rejected_images")

PATCHES_DIR            = os.path.join(OUTPUT_DIR, "patches")
PATCHES_ORIGINALS_DIR  = os.path.join(PATCHES_DIR, "originals")
PATCHES_GRAYSCALE_DIR  = os.path.join(PATCHES_DIR, "grayscale")
PATCHES_SOBEL_DIR      = os.path.join(PATCHES_DIR, "sobel")
PATCHES_CANNY_DIR      = os.path.join(PATCHES_DIR, "canny")
PATCHES_DETAIL_DIR     = os.path.join(PATCHES_DIR, "detail")

REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# Directories created up-front so every module can just write into them.
ALL_OUTPUT_DIRS = [
    OUTPUT_DIR, FULL_IMAGES_DIR, GRAYSCALE_DIR, SOBEL_DIR, CANNY_DIR,
    DETAIL_DIR, REJECTED_DIR, PATCHES_DIR, PATCHES_ORIGINALS_DIR,
    PATCHES_GRAYSCALE_DIR, PATCHES_SOBEL_DIR, PATCHES_CANNY_DIR,
    PATCHES_DETAIL_DIR, REPORTS_DIR,
]


def ensure_output_dirs():
    """Create every output directory (idempotent). Called once from main.py."""
    for d in ALL_OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)


# ----------------------------------------------------------------------
# IMAGE LOADING
# ----------------------------------------------------------------------
# .heic/.heif (iPhone default photo format) are supported natively —
# quality_check.load_image_bgr() decodes them automatically via Pillow +
# pillow-heif, then everything downstream (crop/preprocess/patch/save)
# treats them exactly like any other format. Outputs are always written
# as .jpg regardless of the input format (see main.py's save_uint8()).
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".heic", ".heif")

# ----------------------------------------------------------------------
# QUALITY VALIDATION (quality_check.py)
# ----------------------------------------------------------------------
MIN_WIDTH  = 300     # px — below this, a mobile photo is too small to be useful
MIN_HEIGHT = 300

MIN_BRIGHTNESS = 25    # mean grayscale intensity (0-255) — below = too dark
MAX_BRIGHTNESS = 230   # above = blown out / overexposed

# Laplacian variance threshold. Lower value = blurrier image.
# 100 is a common practical starting point for "is this photo in focus";
# tune this against your own dataset once you have real rejects to look at.
BLUR_THRESHOLD = 100.0

# Laplacian variance scales up with resolution (more pixels -> more raw
# high-frequency content) even at the same true sharpness, so phones that
# shoot at very different resolutions would get inconsistently judged
# against one fixed BLUR_THRESHOLD. We measure blur on a copy resized so
# its longer side is BLUR_CHECK_MAX_DIM px, which makes the score
# comparable across every input resolution.
BLUR_CHECK_MAX_DIM = 1200

# ----------------------------------------------------------------------
# PART DETECTION / CROPPING (crop_part.py)
# ----------------------------------------------------------------------
CROP_PADDING = 25              # px of margin kept around the detected part
MIN_CONTOUR_AREA_RATIO = 0.03  # a candidate contour must cover at least
                                # this fraction of the image area to be
                                # considered "the part" and not noise

# Canny thresholds used for part-detection edges are computed per-image
# (median-based "auto Canny") instead of one fixed pair, because a messy
# / cluttered / uneven background needs a different edge sensitivity than
# a clean one — a single fixed threshold either misses the part outline
# on some backgrounds or picks up background clutter as "the part" on
# others. CROP_CANNY_LOW/HIGH remain as the fallback if CROP_CANNY_AUTO
# is turned off.
CROP_CANNY_AUTO  = True
CROP_CANNY_SIGMA = 0.33         # standard auto-Canny sigma (Rosebrock method)
CROP_CANNY_LOW  = 50
CROP_CANNY_HIGH = 150
CROP_DILATE_KERNEL = (9, 9)    # closes gaps in the edge map before contour search
CROP_DILATE_ITER   = 3

# On a busy/cluttered background the edge-contour bounding box is often
# a good but loose rectangle (it can include a sliver of background in
# the corners). GrabCut refines that rectangle into a proper foreground
# mask and re-tightens the crop to the actual part pixels. If GrabCut
# produces a degenerate mask (too small / too large / failed), we fall
# straight back to the contour bounding box, so this only ever helps.
CROP_USE_GRABCUT_REFINE = True
CROP_GRABCUT_ITER = 5

# ----------------------------------------------------------------------
# BACKGROUND ERASURE
# ----------------------------------------------------------------------
# The crop above only trims to a bounding RECTANGLE around the part --
# for anything non-rectangular that still leaves real background visible
# in the corners/margins of the crop, which then gets sliced into
# patches like everything else: pure-background patches with no defect
# information, diluting the dataset and wasting model training time on
# uninformative examples.
#
# When True, the GrabCut foreground mask (already computed above to
# tighten the crop) is reused to actually erase the background: every
# pixel GrabCut identified as NOT part of the part gets replaced with a
# flat neutral fill instead of being left as real background texture.
# Requires CROP_USE_GRABCUT_REFINE=True (no mask exists otherwise -- if
# grabcut is off or fails on a given image, that image's background is
# simply left uncropped/unerased, same as before).
CROP_ERASE_BACKGROUND = True

# Same neutral grey used for letterbox padding (see LETTERBOX_PAD_COLOR
# below), so erased-background and padded-canvas regions look the same
# and are equally easy for the downstream patch filter to recognize as
# "not real content". Kept as its own constant (rather than importing
# LETTERBOX_PAD_COLOR here) because this section is defined before the
# RESIZE section below.
CROP_BG_FILL_COLOR = (114, 114, 114)

# Gaussian-blur sigma (px) used to soften the mask edge before erasing,
# so the part/background boundary fades smoothly instead of leaving a
# hard, artificial edge sitting exactly on the part's silhouette -- a
# hard edge there would otherwise show up as a strong (fake) line in the
# Sobel/Canny/detail channels, right where a real edge-adjacent defect
# might be. 0 disables feathering (hard mask edge).
CROP_MASK_FEATHER_PX = 15

# Edge-contour detection AND GrabCut are both run on a downscaled COPY of
# the photo, not the full-resolution original. GrabCut's cost scales with
# pixel count — at a real 12MP+ mobile-phone resolution (e.g. 4032x3024)
# it takes 40-50+ seconds and multiple GB of RAM PER IMAGE, which is slow
# enough (and memory-hungry enough) to get the whole batch killed by the
# OS on the 2nd or 3rd image on a typical machine. None of that resolution
# is actually needed just to find a bounding box: detection runs on a copy
# capped at CROP_DETECT_MAX_DIM px on the long side, and the resulting
# box/mask coordinates are scaled back up to full resolution before the
# ACTUAL crop happens — so the pixels that get cropped, and everything
# downstream of that, are still full original resolution. Only the
# (disposable) detection step is cheap.
CROP_DETECT_MAX_DIM = 900

# ----------------------------------------------------------------------
# RESIZE
# ----------------------------------------------------------------------
# IMPORTANT — this used to force EVERY image down to a fixed 1024x1024
# regardless of native camera resolution. That's the reason mm-scale
# burrs/rust/defects were disappearing into patches: a typical mobile
# photo crop is 2000-3000+ px on a side, so squeezing it down to 1024
# throws away 50-65% of the linear pixel density before the image is
# even patched. A 1mm burr that was ~8px wide in the original photo
# could shrink to ~3px — not enough signal for a model (or a human) to
# reliably tell apart from noise, and it only gets softer after
# denoising. Preserving native resolution is what actually fixes "patches
# too small to see the defect" — the 128px PATCH_SIZE itself is a
# reasonable, standard choice for patch-based defect/anomaly detection
# and does not need to change.
#
# New behavior: images are NOT downscaled unless they exceed
# MAX_WORKING_DIM on the long side (a safety cap for extreme
# resolutions, e.g. 48MP phones shooting 8000x6000, so CLAHE/Sobel/Canny/
# patching still run in bounded time/memory). Below that cap, the
# cropped part keeps its full native resolution all the way through the
# pipeline and into the patches. The canvas is only padded (never
# stretched) up to the nearest multiple of PATCH_STRIDE on each axis so
# patch extraction tiles it cleanly with no wasted/duplicated edge
# patches — NOT padded up to some arbitrary fixed square size.
MAX_WORKING_DIM = 3000  # safety cap only; most real photos won't hit this

# Kept for backward compatibility with any other code that imports it;
# no longer used to force a fixed canvas size (see MAX_WORKING_DIM above).
RESIZE_DIM = MAX_WORKING_DIM

# A plain cv2.resize(img, (DIM, DIM)) stretches non-square crops, which
# distorts the true shape/size of small defects (a round burr can become
# an oval one) — bad for a model meant to learn what a defect actually
# looks like. LETTERBOX_RESIZE=True preserves aspect ratio: it only
# scales DOWN (never up) if the long side exceeds MAX_WORKING_DIM, then
# pads with a neutral grey up to the nearest clean multiple of
# PATCH_STRIDE on each axis.
LETTERBOX_RESIZE = True
LETTERBOX_PAD_COLOR = (114, 114, 114)  # neutral grey, same convention YOLO uses

# ----------------------------------------------------------------------
# CONTRAST ENHANCEMENT (CLAHE)
# ----------------------------------------------------------------------
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID  = (8, 8)

# ----------------------------------------------------------------------
# NOISE REDUCTION
# ----------------------------------------------------------------------
# Kept intentionally small/mild: strong denoising is exactly what would
# wipe out a sub-millimeter burr along with the sensor noise, so we lean
# on a small kernel here and let unsharp masking (below) recover fine
# detail afterwards rather than using a bigger blur upfront.
GAUSSIAN_BLUR_KSIZE = (3, 3)   # must be odd, odd (e.g. (3,3), (5,5), (7,7))

# Unsharp masking (sharpen = original + amount * (original - blurred))
# applied right after denoising, before edge extraction. This is what
# recovers/boosts the very fine, low-contrast texture — tiny burrs,
# hairline scratches, pitting — that CLAHE + denoise alone can leave
# looking flat, without re-introducing the sensor noise CLAHE/denoise
# just removed.
UNSHARP_SIGMA  = 3.0   # Gaussian blur sigma used to build the sharpening mask
UNSHARP_AMOUNT = 1.5   # how strongly the high-frequency detail is boosted

# ----------------------------------------------------------------------
# EDGE EXTRACTION
# ----------------------------------------------------------------------
SOBEL_KSIZE  = 3

# Fixed Canny thresholds are brittle across a batch of mobile photos shot
# under different lighting — too high and small/faint burrs vanish, too
# low and every bit of surface texture becomes "an edge". CANNY_AUTO
# computes per-image thresholds from the image's own median intensity
# (the well-known "auto Canny" heuristic) so sensitivity adapts instead
# of being one-size-fits-all. CANNY_LOW/HIGH_THRESHOLD remain as the
# manual fallback if CANNY_AUTO is turned off.
CANNY_AUTO  = True
CANNY_SIGMA = 0.33
CANNY_LOW_THRESHOLD  = 50
CANNY_HIGH_THRESHOLD = 150

# ----------------------------------------------------------------------
# DETAIL / MICRO-DEFECT MAP (Difference of Gaussians)
# ----------------------------------------------------------------------
# A fifth representation alongside color/gray/sobel/canny, purpose-built
# for tiny, low-contrast, mm-scale defects (burrs, small dents, shallow
# scratches) that don't always survive as clean lines in Sobel/Canny.
# DoG = blur(sigma1) - blur(sigma2): subtracting two different amounts of
# blur cancels out large, smooth, low-frequency shape/shading (the part's
# overall geometry, lighting falloff) and keeps only small-scale local
# variation — which is exactly what a small burr or scratch is. The
# result is then contrast-stretched so faint micro-defects become
# clearly visible instead of a near-flat grey.
DOG_SIGMA1 = 1.0    # small sigma -> keeps fine detail
DOG_SIGMA2 = 4.0    # large sigma -> the "background shape" to subtract out
DETAIL_GAIN = 4.0   # contrast stretch applied to the DoG response

# ----------------------------------------------------------------------
# PATCH EXTRACTION
# ----------------------------------------------------------------------
# 128px @ 50% overlap (old settings) produces 2,000+ patches PER
# REPRESENTATION on a full-res (~3000px) photo -- 10,000+ patches per
# single image across the 5 representations (originals/gray/sobel/canny/
# detail). That's both why patches looked too small/fragmented to give a
# burr enough surrounding context, and (combined with the in-memory
# accumulator in patch_generator.py) why the run ran out of RAM and
# crashed after only a few images.
#
# 256px patches with 25% overlap (stride = 192) cut that to ~225-500
# patches/representation on the same photo (~9x fewer) while giving the
# model ~4x more surrounding context per patch -- a burr a few px wide
# is easier to recognize as "not just noise" against more surrounding
# surface. There's still enough overlap (192px stride on a 256px patch)
# that nothing on a patch boundary is split away from every patch.
PATCH_SIZE   = 256
PATCH_STRIDE = 192  # 25% overlap

# A patch sliced from a mostly-erased-background region (see
# CROP_ERASE_BACKGROUND above) is still just flat filler with nothing for
# a defect-detection model to learn from -- worse than being merely
# uninformative, a large flat region can actually get learned as "normal"
# even though it's not real part surface at all. Patches are skipped
# entirely (not saved, not written to the .npy arrays, not added to the
# index) when more than this fraction of their pixels fall outside the
# GrabCut foreground mask. Only takes effect on images where a mask was
# produced (CROP_USE_GRABCUT_REFINE succeeded); images without one are
# patched exactly as before.
PATCH_MAX_BACKGROUND_RATIO = 0.5

# ----------------------------------------------------------------------
# MISC
# ----------------------------------------------------------------------
JPEG_QUALITY = 95
RANDOM_SEED  = 42
