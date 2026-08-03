"""
main.py
-------
Entry point for the dataset preprocessing pipeline.

Running:
    python main.py

will:
    1. Scan raw_dataset/*.{jpg,jpeg,png,bmp,heic,heif} — one flat folder,
       every photo directly inside it (part_1/part_2/... subfolders are
       still supported too, for anyone still using that layout)
    2. Validate each image (resolution / brightness / blur)
       -> reject + copy aside anything that fails
    3. Detect and crop the part region, removing background (edge-contour
       detection + GrabCut refinement, robust to cluttered/uneven backgrounds)
    4. Run the full preprocessing pipeline (letterbox resize, CLAHE,
       grayscale, denoise, unsharp mask, Sobel, Canny, DoG detail map,
       normalize)
    5. Save full-size outputs (full_images/, grayscale/, sobel/, canny/, detail/)
    6. Generate overlapping patches for all 5 representations and save
       them (dataset_processed/patches/...)
    7. Generate the comparison visualizations per image (reports/...)
    8. Write the final CSV dataset report (reports/dataset_report.csv)

This script does NOT train, load, or run any machine learning model. Its
only job is producing a clean, standardized, patch-based dataset that a
future one-class anomaly detection model can be trained on.
"""

import os
import sys
import glob
import time
import traceback

import cv2

import config
from quality_check import validate_image, save_rejected_copy, load_image_bgr
from crop_part import crop_to_part
from preprocess import run_pipeline, to_grayscale
from patch_generator import PatchIndexWriter, NpyAccumulator, generate_and_save_patches
from visualization import generate_report_visuals
from dataset_report import DatasetReport


def _images_directly_in(folder_path: str):
    found = []
    for ext in config.IMAGE_EXTS:
        found.extend(sorted(glob.glob(os.path.join(folder_path, f"*{ext}"))))
        found.extend(sorted(glob.glob(os.path.join(folder_path, f"*{ext.upper()}"))))
    return sorted(set(found))


def find_raw_images(raw_dir: str):
    """
    Return a list of (image_path, part_folder_name) tuples for every
    supported image file under raw_dir.

    Supports two layouts, auto-detected, so the same script works whether
    you dump everything into one flat folder or still split by part:

      1. FLAT (the normal case now): every image sits directly inside
         raw_dir, e.g. raw_dataset/img001.jpg, raw_dataset/img002.heic.
         part_folder is just the raw_dir's own name for every image.
      2. PART SUBFOLDERS (legacy / optional): raw_dir contains
         subfolders (e.g. part_1/, part_2/) and images live inside those.
         part_folder is the subfolder name, same as before.

    If raw_dir has BOTH images directly inside it AND subfolders, both
    are scanned (subfolder name is used as part_folder for the nested
    ones, raw_dir's own name for the flat ones) — nothing is silently
    ignored either way.
    """
    found = []
    if not os.path.isdir(raw_dir):
        return found

    root_label = os.path.basename(os.path.normpath(raw_dir)) or "raw_dataset"
    for path in _images_directly_in(raw_dir):
        found.append((path, root_label))

    part_folders = sorted(
        d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))
    )
    for part_folder in part_folders:
        folder_path = os.path.join(raw_dir, part_folder)
        for path in _images_directly_in(folder_path):
            found.append((path, part_folder))

    return found


def save_uint8(img, path: str):
    """Save a uint8 image (grayscale or RGB-in-memory) to disk as JPEG."""
    if img.ndim == 2:
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
    else:
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])


def process_one_image(path: str, part_folder: str,
                       report: DatasetReport,
                       index_writer: PatchIndexWriter,
                       accumulators: dict) -> None:
    """
    Runs one raw image through the entire pipeline. Any failure at any
    stage is caught, logged to the report as an error, and does NOT stop
    the rest of the batch from processing.
    """
    image_name = os.path.splitext(os.path.basename(path))[0]

    # ---- 1. Quality check --------------------------------------------
    qc = validate_image(path)

    if not qc["passed"]:
        save_rejected_copy(path)
        report.add_row(
            image_name=image_name, part_folder=part_folder,
            width=qc["width"], height=qc["height"],
            brightness=qc["brightness"], blur_score=qc["blur_score"],
            part_detected=None, patch_count=0,
            processing_status="Rejected", notes=qc["reason"] or "Unknown reason",
        )
        print(f"  [REJECT] {image_name}: {qc['reason']}")
        return

    # ---- 2. Load + crop -------------------------------------------------
    img_bgr = load_image_bgr(path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    cropped_bgr, bbox, part_detected, fg_mask = crop_to_part(img_bgr)
    cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)

    # ---- 3. Full preprocessing pipeline --------------------------------
    result = run_pipeline(cropped_rgb, fg_mask=fg_mask)

    # ---- 4. Save full-size outputs --------------------------------------
    save_uint8(result["enhanced_rgb"], os.path.join(config.FULL_IMAGES_DIR, f"{image_name}.jpg"))
    save_uint8(result["gray_denoised"], os.path.join(config.GRAYSCALE_DIR, f"{image_name}.jpg"))
    save_uint8(result["sobel"], os.path.join(config.SOBEL_DIR, f"{image_name}.jpg"))
    save_uint8(result["canny"], os.path.join(config.CANNY_DIR, f"{image_name}.jpg"))
    save_uint8(result["detail"], os.path.join(config.DETAIL_DIR, f"{image_name}.jpg"))

    # ---- 5. Patch generation --------------------------------------------
    patch_count = generate_and_save_patches(
        image_basename=image_name,
        original_uint8=result["enhanced_rgb"],
        original_norm=result["resized_rgb_normalized"],
        gray_uint8=result["gray_denoised"],
        gray_norm=result["gray_denoised_normalized"],
        sobel_uint8=result["sobel"],
        sobel_norm=result["sobel_normalized"],
        canny_uint8=result["canny"],
        canny_norm=result["canny_normalized"],
        detail_uint8=result["detail"],
        detail_norm=result["detail_normalized"],
        index_writer=index_writer,
        accumulators=accumulators,
        fg_mask=result.get("fg_mask"),
    )

    # ---- 6. Visualizations -----------------------------------------------
    gray_before_clahe = to_grayscale(result["resized_rgb"])
    generate_report_visuals(
        image_name=image_name,
        raw_rgb=img_rgb,
        resized_rgb=result["resized_rgb"],
        enhanced_rgb=result["enhanced_rgb"],
        gray_before=gray_before_clahe,
        gray_after=result["gray"],
        sobel=result["sobel"],
        canny=result["canny"],
        detail=result["detail"],
    )

    # ---- 7. Report row -----------------------------------------------------
    report.add_row(
        image_name=image_name, part_folder=part_folder,
        width=qc["width"], height=qc["height"],
        brightness=qc["brightness"], blur_score=qc["blur_score"],
        part_detected=part_detected, patch_count=patch_count,
        processing_status="Success",
        notes="" if part_detected else "Part contour not confidently detected; used full frame",
    )
    print(f"  [OK]     {image_name}  ->  {patch_count} patches"
          + ("" if part_detected else "  (part not auto-detected, used full frame)"))


def main():
    start_time = time.time()
    config.ensure_output_dirs()

    images = find_raw_images(config.RAW_DATASET_DIR)
    if not images:
        print(f"No images found under {config.RAW_DATASET_DIR}/")
        print("Expected structure: just drop all your photos directly into")
        print(f"  {config.RAW_DATASET_DIR}/img001.jpg, {config.RAW_DATASET_DIR}/img002.heic, ...")
        print("(part_1/part_2/... subfolders are still supported too, if you have them.)")
        sys.exit(1)

    print(f"Found {len(images)} raw image(s) across "
          f"{len(set(p for _, p in images))} folder(s). Starting pipeline...\n")

    report = DatasetReport()
    index_writer = PatchIndexWriter()
    accumulators = {
        "originals": NpyAccumulator("originals"),
        "grayscale": NpyAccumulator("grayscale"),
        "sobel": NpyAccumulator("sobel"),
        "canny": NpyAccumulator("canny"),
        "detail": NpyAccumulator("detail"),
    }

    for i, (path, part_folder) in enumerate(images, start=1):
        print(f"[{i}/{len(images)}] {part_folder}/{os.path.basename(path)}")
        try:
            process_one_image(path, part_folder, report, index_writer, accumulators)
        except Exception as e:
            image_name = os.path.splitext(os.path.basename(path))[0]
            print(f"  [ERROR]  {image_name}: {e}")
            traceback.print_exc()
            report.add_row(
                image_name=image_name, part_folder=part_folder,
                width=None, height=None, brightness=None, blur_score=None,
                part_detected=None, patch_count=0,
                processing_status="Error", notes=str(e),
            )

    print("\nSaving combined patch arrays (.npy)...")
    for name, acc in accumulators.items():
        out_path = acc.save()
        if out_path:
            print(f"  {name}: {out_path}")

    print("Saving patch index...")
    index_writer.save()

    print("Saving dataset report...")
    report_path = report.save_csv()

    elapsed = time.time() - start_time
    summary = report.summary()

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Total images scanned : {summary['total_images']}")
    print(f"  Succeeded          : {summary['succeeded']}")
    print(f"  Rejected           : {summary['rejected']}")
    print(f"  Errored            : {summary['errored']}")
    print(f"Total patches created: {summary['total_patches']}")
    print(f"Elapsed time         : {elapsed:.1f}s")
    print(f"\nDataset report       : {report_path}")
    print(f"Processed dataset dir: {config.OUTPUT_DIR}")
    print(f"Visualizations dir   : {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
