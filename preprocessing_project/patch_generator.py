"""
patch_generator.py
-------------------
Slices each processed full image into overlapping patches (PATCH_SIZE,
default 128x128, stride PATCH_STRIDE, default 64 -> 50% overlap) for four
parallel representations of the same image:

    - originals  : the CLAHE-enhanced color image (3-channel)
    - grayscale  : denoised grayscale (1-channel)
    - sobel      : Sobel edge magnitude (1-channel)
    - canny      : Canny binary edges (1-channel)

50% overlap matters here specifically because the brief notes defects can
appear near edges — a non-overlapping grid could cut a small burr or
scratch across a patch boundary and dilute it into two "mostly normal
looking" patches. With 50% overlap, anything on a boundary still falls
fully inside at least one neighboring patch.

Two outputs are produced per patch type, for two different downstream
uses:
    1. Individual PNG files on disk under dataset_processed/patches/<type>/
       -- for humans to visually spot-check what the model will actually see.
    2. One combined, normalized [0,1] float32 .npy array per type covering
       the WHOLE dataset -- this is what a future PyTorch Dataset would
       load directly for training, since re-reading thousands of small
       PNGs from disk on every epoch is slow.
A patch_index.csv maps every patch back to its source image and its
(x, y) coordinates in that image, for traceability.
"""

import os
import csv
import numpy as np
import cv2

import config


def extract_patches(image: np.ndarray,
                     patch_size: int = config.PATCH_SIZE,
                     stride: int = config.PATCH_STRIDE):
    """
    Slide a (patch_size x patch_size) window with the given stride over an
    image (H, W) or (H, W, C) and return:
        patches -> list of np.ndarray, each (patch_size, patch_size[, C])
        coords  -> list of (y, x) top-left coordinates for each patch

    Guarantees full coverage of the bottom/right edges even when stride
    does not evenly divide (dimension - patch_size), by adding one final
    row/column of patches flush against the edge if needed.
    """
    h, w = image.shape[:2]
    patches, coords = [], []

    if h < patch_size or w < patch_size:
        # Image (after resize this shouldn't normally happen, but guard
        # against it rather than crashing on a pathological input)
        return patches, coords

    y = 0
    while y + patch_size <= h:
        x = 0
        while x + patch_size <= w:
            patches.append(image[y:y + patch_size, x:x + patch_size])
            coords.append((y, x))
            x += stride
        y += stride

    if (h - patch_size) % stride != 0:
        y = h - patch_size
        x = 0
        while x + patch_size <= w:
            patches.append(image[y:y + patch_size, x:x + patch_size])
            coords.append((y, x))
            x += stride

    if (w - patch_size) % stride != 0:
        x = w - patch_size
        y = 0
        while y + patch_size <= h:
            patches.append(image[y:y + patch_size, x:x + patch_size])
            coords.append((y, x))
            y += stride

    return patches, coords


class PatchIndexWriter:
    """Accumulates (patch_id, patch_type, source_image, y, x) rows and
    writes them to patches/patch_index.csv at the end of the run."""

    def __init__(self):
        self.rows = []
        self._next_id = 0

    def add(self, patch_type: str, source_image: str, y: int, x: int) -> int:
        patch_id = self._next_id
        self.rows.append({
            "patch_id": patch_id,
            "patch_type": patch_type,
            "source_image": source_image,
            "y": y,
            "x": x,
        })
        self._next_id += 1
        return patch_id

    def save(self, path: str = None):
        path = path or os.path.join(config.PATCHES_DIR, "patch_index.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["patch_id", "patch_type", "source_image", "y", "x"])
            writer.writeheader()
            writer.writerows(self.rows)
        return path


class NpyAccumulator:
    """
    Collects normalized patches for one patch type (originals / grayscale
    / sobel / canny / detail) across the whole dataset run, then writes
    them out as one combined .npy array.

    IMPORTANT: this used to just append every patch to a Python list and
    only write to disk once, at the very end of the whole dataset run.
    With thousands of patches coming out of EVERY image, that list grew
    without bound for the entire batch and was the actual reason the
    pipeline ran out of RAM and crashed partway through (not just the
    patch size/count on its own). Now it flushes to a small on-disk
    shard every `flush_every` patches, so peak memory stays bounded no
    matter how many images or patches are in the dataset, then merges
    the shards into the final combined .npy at the end using a
    memory-mapped array (so the merge step itself doesn't need to hold
    everything in RAM either).
    """

    def __init__(self, name: str, flush_every: int = 2000):
        self.name = name
        self.flush_every = flush_every
        self._patches = []
        self._shard_paths = []
        self._shard_dir = os.path.join(config.PATCHES_DIR, "_shards")

    def add(self, normalized_patch: np.ndarray):
        self._patches.append(normalized_patch.astype(np.float32))
        if len(self._patches) >= self.flush_every:
            self._flush()

    def _flush(self):
        if not self._patches:
            return
        os.makedirs(self._shard_dir, exist_ok=True)
        shard_path = os.path.join(
            self._shard_dir, f"{self.name}_{len(self._shard_paths):05d}.npy"
        )
        np.save(shard_path, np.stack(self._patches, axis=0))
        self._shard_paths.append(shard_path)
        self._patches = []  # release this batch's memory

    def save(self, out_dir: str = config.PATCHES_DIR):
        self._flush()  # write out whatever's left in the current batch
        if not self._shard_paths:
            return None

        out_path = os.path.join(out_dir, f"{self.name}_patches.npy")

        # Figure out the combined shape without loading shard data into RAM.
        shard_arrays = [np.load(p, mmap_mode="r") for p in self._shard_paths]
        total = sum(a.shape[0] for a in shard_arrays)
        patch_shape = shard_arrays[0].shape[1:]
        dtype = shard_arrays[0].dtype

        merged = np.lib.format.open_memmap(
            out_path, mode="w+", dtype=dtype, shape=(total,) + patch_shape
        )
        idx = 0
        for arr in shard_arrays:
            n = arr.shape[0]
            merged[idx:idx + n] = arr[:]
            idx += n
        merged.flush()
        del merged, shard_arrays

        for p in self._shard_paths:
            os.remove(p)
        if os.path.isdir(self._shard_dir) and not os.listdir(self._shard_dir):
            os.rmdir(self._shard_dir)

        return out_path


def _save_patch_png(patch: np.ndarray, out_path: str):
    """Save a single uint8 patch (grayscale or RGB) as a PNG."""
    if patch.ndim == 2:
        cv2.imwrite(out_path, patch)
    else:
        # patch is RGB in memory -> convert to BGR for cv2.imwrite
        cv2.imwrite(out_path, cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))


def generate_and_save_patches(image_basename: str,
                               original_uint8: np.ndarray,
                               original_norm: np.ndarray,
                               gray_uint8: np.ndarray,
                               gray_norm: np.ndarray,
                               sobel_uint8: np.ndarray,
                               sobel_norm: np.ndarray,
                               canny_uint8: np.ndarray,
                               canny_norm: np.ndarray,
                               index_writer: "PatchIndexWriter",
                               accumulators: dict,
                               detail_uint8: np.ndarray = None,
                               detail_norm: np.ndarray = None,
                               fg_mask: np.ndarray = None) -> int:
    """
    Extracts and saves patches for every representation of one image
    (originals / grayscale / sobel / canny, plus the optional detail/DoG
    micro-defect channel).

    `accumulators` is a dict of {"originals": NpyAccumulator, "grayscale":
    NpyAccumulator, "sobel": NpyAccumulator, "canny": NpyAccumulator,
    "detail": NpyAccumulator} — created once in main.py and passed in
    here so patches from every image in the dataset accumulate into the
    same combined arrays. detail_uint8/detail_norm are optional so this
    function still works if a caller doesn't have a detail map to pass.

    fg_mask (optional): uint8 0/255 foreground mask, same H,W as the
    other arrays (from preprocess.run_pipeline's "fg_mask", itself from
    crop_part.py's background detection). When given, any patch whose
    background fraction exceeds config.PATCH_MAX_BACKGROUND_RATIO is
    skipped entirely for every representation -- not saved as a PNG, not
    added to the .npy accumulators, not written to the index -- so
    empty/background-only tiles don't end up in the trained-on dataset.
    If fg_mask is None (no mask was available for this image), every
    patch is kept, same as before.

    Returns the number of patches actually saved for this image (same
    count for every type, since they're sliced from co-registered
    images) -- i.e. after any background-only patches were skipped.
    """
    orig_patches, coords = extract_patches(original_uint8)
    orig_norm_patches, _ = extract_patches(original_norm)
    gray_patches, _ = extract_patches(gray_uint8)
    gray_norm_patches, _ = extract_patches(gray_norm)
    sobel_patches, _ = extract_patches(sobel_uint8)
    sobel_norm_patches, _ = extract_patches(sobel_norm)
    canny_patches, _ = extract_patches(canny_uint8)
    canny_norm_patches, _ = extract_patches(canny_norm)

    has_detail = detail_uint8 is not None and detail_norm is not None and "detail" in accumulators
    if has_detail:
        detail_patches, _ = extract_patches(detail_uint8)
        detail_norm_patches, _ = extract_patches(detail_norm)

    mask_patches = None
    if fg_mask is not None:
        mask_patches, _ = extract_patches(fg_mask)

    n = len(coords)
    if n == 0:
        return 0

    saved = 0
    for i in range(n):
        if mask_patches is not None:
            bg_ratio = 1.0 - (float(mask_patches[i].mean()) / 255.0)
            if bg_ratio > config.PATCH_MAX_BACKGROUND_RATIO:
                continue  # mostly background -- skip this patch entirely

        y, x = coords[i]

        patch_id = index_writer.add("originals", image_basename, y, x)
        _save_patch_png(
            orig_patches[i],
            os.path.join(config.PATCHES_ORIGINALS_DIR, f"{image_basename}_p{patch_id:05d}.png"),
        )
        accumulators["originals"].add(orig_norm_patches[i])

        patch_id = index_writer.add("grayscale", image_basename, y, x)
        _save_patch_png(
            gray_patches[i],
            os.path.join(config.PATCHES_GRAYSCALE_DIR, f"{image_basename}_p{patch_id:05d}.png"),
        )
        accumulators["grayscale"].add(gray_norm_patches[i])

        patch_id = index_writer.add("sobel", image_basename, y, x)
        _save_patch_png(
            sobel_patches[i],
            os.path.join(config.PATCHES_SOBEL_DIR, f"{image_basename}_p{patch_id:05d}.png"),
        )
        accumulators["sobel"].add(sobel_norm_patches[i])

        patch_id = index_writer.add("canny", image_basename, y, x)
        _save_patch_png(
            canny_patches[i],
            os.path.join(config.PATCHES_CANNY_DIR, f"{image_basename}_p{patch_id:05d}.png"),
        )
        accumulators["canny"].add(canny_norm_patches[i])

        if has_detail:
            patch_id = index_writer.add("detail", image_basename, y, x)
            _save_patch_png(
                detail_patches[i],
                os.path.join(config.PATCHES_DETAIL_DIR, f"{image_basename}_p{patch_id:05d}.png"),
            )
            accumulators["detail"].add(detail_norm_patches[i])

        saved += 1

    return saved
