# Automotive Part Dataset Preprocessing Pipeline

A complete, standalone **image preprocessing and dataset preparation
pipeline** for automotive sheet-metal / stamped / bracket parts,
photographed with a mobile camera. It does **not** train or run any
model — its only job is turning raw, inconsistent phone photos into a
clean, standardized, patch-based dataset ready for a future one-class
anomaly detection model to be trained on.

Only OK (normal) part images are assumed to exist right now — that's
fine, this pipeline doesn't need defect examples; it processes whatever
images you give it the same way regardless.

---

## Changelog — what's new in this version

1. **Single flat `raw_dataset/` folder.** Drop every photo straight in —
   no more splitting into `part_1/part_2/...` subfolders. (Old
   subfolder layout still works too, if you have one already.)
2. **EXIF auto-rotation, for every format.** All images (not just HEIC)
   now load through Pillow with `exif_transpose()`, so a phone photo
   stored "sideways" with a rotation flag is read upright — this used to
   silently break cropping/patch coordinates on affected photos.
3. **Cluttered/uneven backgrounds handled better.** Part detection now
   uses per-image adaptive ("auto") Canny thresholds, a solidity check so
   background clutter doesn't get mistaken for the part, and a GrabCut
   refinement pass that tightens the crop to the actual part pixels.
4. **Small, mm-scale defects (burrs, hairline scratches) are easier to
   see and to learn from:**
   - Letterbox (aspect-preserving) resize instead of stretch-to-square,
     so a defect's true shape/size isn't distorted.
   - Unsharp masking recovers fine, low-contrast texture that denoising
     alone flattens out.
   - Auto-thresholded Canny adapts edge sensitivity per photo instead of
     one fixed setting for every lighting condition.
   - A brand-new **detail map** (Difference-of-Gaussians) — a 5th
     representation purpose-built to make small, low-contrast surface
     defects stand out clearly, saved and patched right alongside the
     original four (`dataset_processed/detail/`).
5. **Resolution-normalized blur scoring**, so the quality-gate threshold
   means the same thing regardless of which phone/resolution shot the
   photo.

Everything else — the overall stage order, patch-based `.npy` output
format, one-class-model-ready design, and the rest of the files — works
the same way it did before; these are accuracy/robustness improvements
layered onto the existing pipeline, not a rewrite.

---

## 0. Quick Start

### Step 0 — Lay out your raw images
```
preprocessing_project/
├── raw_dataset/
│   ├── img001.jpg
│   ├── img002.heic
│   ├── img003.png
│   └── ...
├── config.py
├── quality_check.py
├── crop_part.py
├── preprocess.py
├── patch_generator.py
├── visualization.py
├── dataset_report.py
├── main.py
├── requirements.txt
└── README.md
```
Just drop every photo straight into `raw_dataset/` — one flat folder,
no `part_1/part_2/...` subfolders required. Mix `.jpg` / `.jpeg` /
`.png` / `.bmp` / **`.heic` / `.heif`** freely in the same folder;
iPhone photos in their native HEIC format work directly, no manual
conversion step needed — the pipeline auto-detects each file's format
and decodes it accordingly, and also auto-corrects EXIF rotation (a
photo your phone stored "sideways" with a rotation flag is read the
right way up, not literally sideways) so cropping/patching aren't
thrown off by an unrotated frame. Every output image the pipeline
produces (full_images/, grayscale/, sobel/, canny/, detail/, patches/)
is saved as `.jpg`/`.png` regardless of the input format.

> Still have images split into `part_1/`, `part_2/`, ... subfolders from
> an older run? That layout still works too — `main.py` scans both a
> flat folder and part-subfolders automatically, so nothing breaks.

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```
Runs fine on CPU — there's no GPU-dependent code anywhere in this
project (no model here at all, just classical image processing).

### Step 2 — Run the pipeline
```bash
python main.py
```
That's it — one command scans `raw_dataset/`, validates, crops,
preprocesses, patches, visualizes, and reports on every image.

---

## 1. What the Pipeline Does, Stage by Stage

```
Raw image (raw_dataset/*.jpg / .heic / ...)
   |
   v
[1] Load via Pillow + auto EXIF-rotate (same code path for every format)
   |
   v
[2] Quality Validation  ---(fail)--> dataset_processed/rejected_images/
   |  (resolution, brightness, resolution-normalized blur)
   v (pass)
[3] Part Detection & Cropping (auto-Canny + morphology + GrabCut
   |  refinement, run on a small downscaled copy for speed — full-res
   |  original is what actually gets cropped, so no detail is lost)
   v
[4] Resize only if needed (native resolution is preserved unless the
   |  photo exceeds MAX_WORKING_DIM; padded, never stretched, up to the
   |  nearest patch-stride multiple — keeps mm-scale defects visible)
   v
[5] CLAHE contrast enhancement
   |
   v
[6] Grayscale conversion
   |
   v
[7] Mild Gaussian denoise + unsharp masking (recovers fine mm-scale
   |  texture that denoising alone would flatten out)
   v
[8] Edge/defect extraction: Sobel + auto-thresholded Canny + DoG
   |  "detail" micro-defect map (three parallel outputs)
   v
[9] Normalize 0-255 -> 0-1 (float32)
   |
   v
[10] Overlapping 128x128 patches (stride 64) for all 5 representations
   |
   v
Saved to dataset_processed/ + reports/
```

### 1.1 Loading + Quality Validation (`quality_check.py`)
`load_image_bgr()` is the single entry point every image goes through —
`.jpg`/`.jpeg`/`.png`/`.bmp`/`.heic`/`.heif` are ALL decoded through
Pillow (+ `pillow-heif` for HEIC/HEIF) into the same BGR uint8 format,
one code path for every format instead of splitting HEIC off separately.
Every load also runs `PIL.ImageOps.exif_transpose()` first: phones store
"this photo is rotated 90°/180°/270°" as EXIF metadata rather than
actually rotating the pixel data, and OpenCV's `cv2.imread` ignores that
flag. An unrotated frame silently breaks part detection (the crop
bounding box ends up sideways), the resize, and the (x, y) patch
coordinates recorded in `patch_index.csv` — fixing this once here, for
every format, avoids that entire class of bug.

Every image is checked BEFORE anything else touches it:
- **Resolution** — rejects anything smaller than `config.MIN_WIDTH` x
  `config.MIN_HEIGHT` (default 300x300).
- **Brightness** — rejects images whose mean grayscale intensity falls
  outside `[MIN_BRIGHTNESS, MAX_BRIGHTNESS]` (default 25-230 out of 255),
  i.e. too dark or blown-out to see a defect in.
- **Blur** — uses the Laplacian-variance method: a sharp photo has a lot
  of high-frequency edge content, so the variance of its Laplacian is
  high; a blurry photo doesn't. Rejects anything below
  `config.BLUR_THRESHOLD` (default 100.0). The score is computed on a
  copy resized so its longer side is `config.BLUR_CHECK_MAX_DIM` (default
  1200px) first, because raw Laplacian variance scales with resolution —
  without this, a 48MP and a 12MP phone shooting an equally sharp part
  would score very differently against the same fixed threshold.

Rejected images are copied unmodified into
`dataset_processed/rejected_images/` and logged with the specific reason
in the CSV report — nothing is silently dropped.

> **Tuning tip:** the default thresholds are reasonable starting points,
> not universal truths. Run the pipeline once on a real batch, look at
> what landed in `rejected_images/`, and adjust `MIN_BRIGHTNESS`,
> `MAX_BRIGHTNESS`, and `BLUR_THRESHOLD` in `config.py` if you're being
> too strict or too lenient for your actual camera/lighting setup.

### 1.2 Part Detection & Cropping (`crop_part.py`)
Uses **edge-based contour detection** (Canny edges → morphological
dilate/close → find largest, most solid contour) rather than a fixed
brightness threshold, specifically because mobile photos can have a
background that's lighter OR darker than the part depending on the
shot — a simple threshold-and-keep-the-bright-region approach breaks in
exactly that case. Three things make this robust on messy/cluttered
backgrounds specifically:

- **Auto-Canny thresholds** (`config.CROP_CANNY_AUTO`) — computed
  per-image from that image's own median intensity instead of one fixed
  pair for every photo, since a busy or uneven background needs
  different edge sensitivity than a clean one.
- **Solidity-based contour selection** — among contours large enough to
  plausibly be "the part," the one chosen isn't just the largest by raw
  area but the one that's also most rectangular/solid
  (`area / bounding_box_area`). On a cluttered background, the single
  largest contour by area alone is sometimes a stretch of background
  clutter rather than the part itself.
- **GrabCut refinement** (`config.CROP_USE_GRABCUT_REFINE`) — the
  contour's bounding box is often a decent-but-loose rectangle that still
  catches a sliver of background in the corners. GrabCut, seeded from
  that box, is run to pull out an actual foreground mask and re-tighten
  the crop to it. If GrabCut's result looks degenerate (implausibly small
  or large), the code automatically falls back to the contour box, so
  this step can only help, never hurt.

> **Performance note:** edge-contour detection and GrabCut both run on a
> copy of the photo downscaled to `config.CROP_DETECT_MAX_DIM` (default
> 900px on the long side), not the full-resolution original. GrabCut's
> cost scales with pixel count — at a real 12MP+ mobile-phone resolution
> it can take 40-50+ seconds and multiple GB of RAM *per image*, which is
> slow and memory-hungry enough to get a batch run killed by the OS
> partway through (this is almost certainly why a run could previously
> stall or die around the 2nd/3rd image). The bounding box/mask found on
> the small copy is scaled back up to full resolution before the actual
> crop happens, so **the cropped output is still full native
> resolution** — only the disposable search step is downscaled.

A configurable padding margin (`config.CROP_PADDING`) is kept around the
final box so the crop doesn't slice through the part's own edge.

If no confident contour is found, the pipeline **does not fail** — it
falls back to the full, uncropped frame and flags `part_detected=False`
in the report, so you can review those cases rather than losing the
image entirely.

### 1.3 Resolution-Preserving Resize (`preprocess.py`)
**This step used to force every image down to a fixed 1024x1024 square,
which is why mm-scale burrs/rust/defects could end up invisible in the
final patches.** A typical mobile-photo crop is 2000-3000+ px on a side;
squeezing that down to 1024 throws away 50-65% of the linear pixel
density before the image is even patched. A 1mm burr that was ~8px wide
in the original photo could shrink to ~3px — not enough signal for a
model (or a human) to reliably tell apart from noise.

Native resolution is now preserved: the cropped part is **only**
downscaled if it exceeds `config.MAX_WORKING_DIM` on its longer side
(default 3000px — a safety cap for extreme resolutions like 48MP phones,
not a target size most real photos will ever hit). Below that cap, the
image keeps its full native resolution all the way through CLAHE,
denoise, edge extraction, and patch extraction. It's then padded (never
stretched) up to the nearest multiple of `config.PATCH_STRIDE` on each
axis with neutral grey (`config.LETTERBOX_PAD_COLOR`) purely so patch
extraction tiles it cleanly — this is aspect-preserving padding, not a
resize, so it never distorts a defect's true shape (a round burr stays
round). Can be turned off entirely (`config.LETTERBOX_RESIZE = False`)
to skip the downscale cap and only do stride padding.

The 128x128 `PATCH_SIZE` itself does not need to change — overlapping
128px patches are a standard, reasonable choice for patch-based defect/
anomaly detection. The problem was never the patch size; it was the
resolution of the pixels feeding into it.

### 1.4 CLAHE Contrast Enhancement
Applied on the L (lightness) channel of LAB color space, so color
information is untouched — only local contrast is boosted. This is what
makes faint burrs, rust texture, and shallow scratches visible under
inconsistent mobile-camera lighting, without over- or under-exposing the
rest of the part.

### 1.5 Grayscale + Denoise + Unsharp Masking
Standard RGB→grayscale conversion, followed by a small Gaussian blur
(kernel size configurable via `config.GAUSSIAN_BLUR_KSIZE`, now (3,3) by
default — smaller than before) to suppress mobile-sensor noise. The
kernel is kept small specifically so tiny burrs and scratches aren't
smoothed away along with the noise.

Right after that, an **unsharp mask** is applied
(`sharpened = original + amount * (original - heavily_blurred)`,
`config.UNSHARP_SIGMA` / `config.UNSHARP_AMOUNT`). This recovers and
boosts exactly the kind of very fine, low-contrast texture — hairline
scratches, shallow pitting, small burrs — that denoising alone can leave
looking flat, without reintroducing the sensor noise denoising just
removed (the sharpening mask is built from a much more heavily blurred
copy than the noise-scale denoise kernel, so it targets a different
frequency band).

### 1.6 Edge/Defect Extraction: Sobel + Canny + Detail Map
Three parallel representations, extracted from the sharpened image so
the fine detail recovered above actually reaches all of them, not just
the saved grayscale:
- **Sobel** — gradient *magnitude*, good for texture and gradual surface
  abnormalities.
- **Canny** — clean, thin, binary boundary lines, good for scratches and
  edge-damage outlines. Thresholds are now **auto-computed per image**
  (`config.CANNY_AUTO`, same median-based approach as the crop stage)
  instead of one fixed pair — a fixed threshold either erases faint
  small defects under some lighting or turns all surface texture into
  "edges" under other lighting.
- **Detail map (new)** — a Difference-of-Gaussians (DoG) map:
  `blur(sigma=1.0) - blur(sigma=4.0)`, contrast-stretched
  (`config.DOG_SIGMA1` / `DOG_SIGMA2` / `DETAIL_GAIN`). Subtracting two
  different amounts of blur cancels out large, smooth, low-frequency
  shape/shading (the part's overall geometry, lighting falloff) and
  keeps only small-scale local variation — which is exactly the scale a
  mm-size burr or shallow scratch lives at. This is a genuinely different
  signal from Sobel/Canny: those are edge/boundary detectors, this is a
  blob/texture-anomaly detector, and small defects don't always present
  as clean lines. Saved to `dataset_processed/detail/` and
  `reports/detail_comparison/`.

A future model can use any of these, all of them, or compare them as
complementary signals.

### 1.7 Normalization
All uint8 (0-255) representations are also saved as float32 [0,1]
arrays — this is the numeric range most neural network training code
expects as input, and normalization happens once, consistently, here
rather than being re-implemented (and potentially re-implemented
inconsistently) in whatever training script uses this dataset later.

### 1.8 Patch Extraction (`patch_generator.py`)
Every processed image is sliced into overlapping `config.PATCH_SIZE`
(default 128x128) patches at `config.PATCH_STRIDE` (default 64, i.e. 50%
overlap) for all **five** representations (original/color, grayscale,
sobel, canny, detail). The 50% overlap specifically matters because
**defects can appear near part edges** — a non-overlapping grid could
cut a small burr or scratch across a patch boundary; with 50% overlap it
still falls fully inside at least one neighboring patch.

Two output forms are produced for each patch type:
1. **Individual PNG files** under `dataset_processed/patches/<type>/` —
   for visually spot-checking exactly what a future model will see.
2. **One combined, normalized `.npy` array per type** covering the
   *whole* dataset (`dataset_processed/patches/<type>_patches.npy`) —
   what a future PyTorch/TensorFlow `Dataset` should actually load for
   training, since re-reading thousands of small PNGs from disk every
   epoch is slow.

`dataset_processed/patches/patch_index.csv` maps every patch back to its
source image and its (x, y) location within that image, for
traceability.

---

## 2. Output Folder Structure

```
dataset_processed/
├── full_images/        <- letterbox-resized + CLAHE-enhanced color images (.jpg)
├── grayscale/           <- resized + CLAHE + grayscale + denoised + sharpened (.jpg)
├── sobel/                <- Sobel edge magnitude maps (.jpg)
├── canny/                 <- auto-thresholded Canny binary edge maps (.jpg)
├── detail/                 <- DoG micro-defect detail maps (.jpg)   [NEW]
├── patches/
│   ├── originals/           <- individual color patch PNGs
│   ├── grayscale/            <- individual grayscale patch PNGs
│   ├── sobel/                 <- individual sobel patch PNGs
│   ├── canny/                  <- individual canny patch PNGs
│   ├── detail/                  <- individual detail-map patch PNGs   [NEW]
│   ├── originals_patches.npy   <- combined normalized array, whole dataset
│   ├── grayscale_patches.npy   <- combined normalized array, whole dataset
│   ├── sobel_patches.npy       <- combined normalized array, whole dataset
│   ├── canny_patches.npy       <- combined normalized array, whole dataset
│   ├── detail_patches.npy      <- combined normalized array, whole dataset   [NEW]
│   └── patch_index.csv         <- patch_id -> source image + (x, y)
└── rejected_images/     <- raw copies of images that failed quality checks

reports/
├── before_after/        <- raw vs. final processed, per image
├── histograms/            <- pixel-intensity histogram, before/after CLAHE
├── clahe_comparison/       <- resized-only vs. CLAHE-enhanced, per image
├── edge_comparison/         <- Sobel vs. Canny, per image
├── detail_comparison/         <- grayscale vs. detail map, per image   [NEW]
└── dataset_report.csv        <- one row per raw image: dimensions,
                                  brightness, blur score, patch count,
                                  processing status, notes
```

---

## 3. Configuration Reference (`config.py`)

| Setting | Default | Purpose |
|---|---|---|
| `MIN_WIDTH` / `MIN_HEIGHT` | 300 / 300 | Minimum acceptable resolution |
| `MIN_BRIGHTNESS` / `MAX_BRIGHTNESS` | 25 / 230 | Acceptable mean brightness range |
| `BLUR_THRESHOLD` | 100.0 | Minimum Laplacian variance to count as "in focus" |
| `BLUR_CHECK_MAX_DIM` | 1200 | **[NEW]** Longer-side size blur is measured at, so the threshold means the same thing across different phone resolutions |
| `CROP_PADDING` | 25 | Pixels of margin kept around the detected part |
| `MIN_CONTOUR_AREA_RATIO` | 0.03 | Minimum contour size (as a fraction of image area) to trust as "the part" |
| `CROP_CANNY_AUTO` / `CROP_CANNY_SIGMA` | True / 0.33 | **[NEW]** Per-image adaptive Canny thresholds for part-detection edges, instead of one fixed pair |
| `CROP_USE_GRABCUT_REFINE` / `CROP_GRABCUT_ITER` | True / 5 | **[NEW]** Tighten the contour bbox into a real foreground mask on cluttered backgrounds |
| `CROP_DETECT_MAX_DIM` | 900 | **[FIXED]** Detection (edge-contour + GrabCut) runs on a copy downscaled to this size for speed/memory; the actual crop still uses full resolution. Previously detection ran at full camera resolution, which could take 40-50+ seconds and multiple GB per image and get a batch run killed by the OS |
| `MAX_WORKING_DIM` | 3000 | **[FIXED]** Safety-cap only — images are NOT downscaled below this size. Replaces the old fixed 1024 target that was destroying mm-scale defect visibility |
| `LETTERBOX_RESIZE` / `LETTERBOX_PAD_COLOR` | True / (114,114,114) | **[FIXED]** Downscale only applies above `MAX_WORKING_DIM`; otherwise this now just pads (never stretches, never shrinks) up to a clean `PATCH_STRIDE` multiple so native resolution reaches the patches intact |
| `CLAHE_CLIP_LIMIT` / `CLAHE_TILE_GRID` | 2.0 / (8,8) | CLAHE contrast enhancement strength/granularity |
| `GAUSSIAN_BLUR_KSIZE` | (3,3) | Denoising kernel size (must be odd,odd) — smaller than before, to preserve tiny defects |
| `UNSHARP_SIGMA` / `UNSHARP_AMOUNT` | 3.0 / 1.5 | **[NEW]** Unsharp-mask strength for recovering fine mm-scale texture |
| `CANNY_AUTO` / `CANNY_SIGMA` | True / 0.33 | **[NEW]** Per-image adaptive Canny thresholds for edge extraction |
| `CANNY_LOW_THRESHOLD` / `CANNY_HIGH_THRESHOLD` | 50 / 150 | Manual fallback Canny thresholds (used only if `CANNY_AUTO=False`) |
| `DOG_SIGMA1` / `DOG_SIGMA2` / `DETAIL_GAIN` | 1.0 / 4.0 / 4.0 | **[NEW]** Difference-of-Gaussians detail/micro-defect map parameters |
| `PATCH_SIZE` / `PATCH_STRIDE` | 128 / 64 | Patch dimensions and overlap |

---

## 4. What This Project Deliberately Does NOT Do

- **No model training or inference.** This is preprocessing only — the
  output is a dataset, not a trained model or a prediction.
- **No defect labeling.** Since only OK images are assumed available
  right now, there's no defect/OK classification happening here; this
  pipeline treats every input image the same way, purely on image
  quality and part-detection grounds, not on whether it's "good" or
  "bad" part-wise.
- **No accuracy claims.** Preprocessing quality affects how *learnable*
  the resulting dataset is for a future model, but doesn't by itself
  determine that model's eventual accuracy — that depends on dataset
  size/diversity, model architecture, and training choices made later.

## 5. File-by-File Summary

| File | Purpose |
|---|---|
| `config.py` | All paths & tunable parameters |
| `quality_check.py` | Unified Pillow+EXIF-safe image loading (every format), resolution / brightness / resolution-normalized blur validation, rejection handling |
| `crop_part.py` | Auto-Canny contour-based part detection + GrabCut refinement + solidity filtering, robust to cluttered backgrounds |
| `preprocess.py` | Letterbox resize, CLAHE, grayscale, denoise, unsharp mask, Sobel, auto-Canny, DoG detail map, normalize |
| `patch_generator.py` | Overlapping patch extraction (now 5 representations) + PNG/`.npy` saving + patch index |
| `visualization.py` | Before/after, histogram, CLAHE, edge, and detail-map comparison figures |
| `dataset_report.py` | Accumulates and writes the final CSV dataset report |
| `main.py` | Orchestrates the full pipeline end to end; scans a flat `raw_dataset/` folder (or legacy part-subfolders) |
