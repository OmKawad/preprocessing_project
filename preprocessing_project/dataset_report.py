"""
dataset_report.py
------------------
Accumulates one row of metadata per raw input image as main.py works
through the dataset, then writes it all out to a single CSV report at
the end of the run: reports/dataset_report.csv

This is the audit trail for the whole pipeline — for every image you can
see exactly what was measured about it, whether it was kept or rejected
and why, and how many patches it produced.
"""

import os
import csv

import config


REPORT_FIELDS = [
    "image_name",
    "part_folder",
    "width",
    "height",
    "brightness",
    "blur_score",
    "part_detected",
    "patch_count",
    "processing_status",
    "notes",
]


class DatasetReport:
    def __init__(self):
        self.rows = []

    def add_row(self, image_name: str, part_folder: str,
                width, height, brightness, blur_score,
                part_detected, patch_count: int,
                processing_status: str, notes: str = ""):
        self.rows.append({
            "image_name": image_name,
            "part_folder": part_folder,
            "width": width,
            "height": height,
            "brightness": round(brightness, 2) if brightness is not None else None,
            "blur_score": round(blur_score, 2) if blur_score is not None else None,
            "part_detected": part_detected,
            "patch_count": patch_count,
            "processing_status": processing_status,
            "notes": notes,
        })

    def save_csv(self, path: str = None) -> str:
        path = path or os.path.join(config.REPORTS_DIR, "dataset_report.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def summary(self) -> dict:
        total = len(self.rows)
        succeeded = sum(1 for r in self.rows if r["processing_status"] == "Success")
        rejected = sum(1 for r in self.rows if r["processing_status"].startswith("Rejected"))
        errored = sum(1 for r in self.rows if r["processing_status"].startswith("Error"))
        total_patches = sum(r["patch_count"] or 0 for r in self.rows)
        return {
            "total_images": total,
            "succeeded": succeeded,
            "rejected": rejected,
            "errored": errored,
            "total_patches": total_patches,
        }
