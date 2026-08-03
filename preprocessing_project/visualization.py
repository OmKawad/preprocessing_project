"""
visualization.py
-----------------
Generates the four comparison figures the brief asks for, per processed
image, saved under reports/. These exist so a human (you, or your
manager) can visually sanity-check what the pipeline is actually doing
to each photo, rather than trusting the numbers in the CSV report alone.

Uses matplotlib with the non-interactive "Agg" backend since this runs
as a batch script with no display attached.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config


def _new_reports_subdir(name: str) -> str:
    path = os.path.join(config.REPORTS_DIR, name)
    os.makedirs(path, exist_ok=True)
    return path


def plot_before_after(raw_rgb: np.ndarray, processed_rgb: np.ndarray,
                       image_name: str, out_dir: str = None) -> str:
    """Side-by-side: raw uncropped input vs. final enhanced/resized output."""
    out_dir = out_dir or _new_reports_subdir("before_after")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(raw_rgb)
    axes[0].set_title("Before (raw input)")
    axes[0].axis("off")

    axes[1].imshow(processed_rgb)
    axes[1].set_title("After (cropped, resized, CLAHE-enhanced)")
    axes[1].axis("off")

    fig.suptitle(image_name)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{image_name}_before_after.png")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_histogram_comparison(gray_before: np.ndarray, gray_after: np.ndarray,
                               image_name: str, out_dir: str = None) -> str:
    """Pixel-intensity histograms before vs. after CLAHE — this is the
    clearest way to show *why* CLAHE helps: a compressed, narrow histogram
    (poor contrast) should visibly spread out after enhancement."""
    out_dir = out_dir or _new_reports_subdir("histograms")
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(gray_before.ravel(), bins=256, range=(0, 255), alpha=0.5,
            label="Before CLAHE", color="tab:blue")
    ax.hist(gray_after.ravel(), bins=256, range=(0, 255), alpha=0.5,
            label="After CLAHE", color="tab:orange")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Pixel count")
    ax.set_title(f"Histogram comparison — {image_name}")
    ax.legend()
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{image_name}_histogram.png")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_clahe_comparison(resized_rgb: np.ndarray, enhanced_rgb: np.ndarray,
                           image_name: str, out_dir: str = None) -> str:
    """Resized-but-unenhanced vs. CLAHE-enhanced, side by side."""
    out_dir = out_dir or _new_reports_subdir("clahe_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(resized_rgb)
    axes[0].set_title("Resized (no enhancement)")
    axes[0].axis("off")

    axes[1].imshow(enhanced_rgb)
    axes[1].set_title("CLAHE-enhanced")
    axes[1].axis("off")

    fig.suptitle(image_name)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{image_name}_clahe.png")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_edge_comparison(sobel: np.ndarray, canny: np.ndarray,
                          image_name: str, out_dir: str = None) -> str:
    """Sobel edge-magnitude map vs. Canny binary edge map, side by side."""
    out_dir = out_dir or _new_reports_subdir("edge_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(sobel, cmap="gray")
    axes[0].set_title("Sobel edge magnitude")
    axes[0].axis("off")

    axes[1].imshow(canny, cmap="gray")
    axes[1].set_title("Canny edges")
    axes[1].axis("off")

    fig.suptitle(image_name)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{image_name}_edges.png")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def plot_detail_comparison(gray_after: np.ndarray, detail: np.ndarray,
                            image_name: str, out_dir: str = None) -> str:
    """Sharpened grayscale vs. the DoG detail/micro-defect map, side by
    side — this is the one to check when hunting for tiny, mm-scale
    burrs/scratches, since they can be much more visible here than in
    the Sobel/Canny views."""
    out_dir = out_dir or _new_reports_subdir("detail_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(gray_after, cmap="gray")
    axes[0].set_title("Grayscale (sharpened)")
    axes[0].axis("off")

    axes[1].imshow(detail, cmap="gray")
    axes[1].set_title("Detail map (DoG micro-defect)")
    axes[1].axis("off")

    fig.suptitle(image_name)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{image_name}_detail.png")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def generate_report_visuals(image_name: str,
                             raw_rgb: np.ndarray,
                             resized_rgb: np.ndarray,
                             enhanced_rgb: np.ndarray,
                             gray_before: np.ndarray,
                             gray_after: np.ndarray,
                             sobel: np.ndarray,
                             canny: np.ndarray,
                             detail: np.ndarray = None) -> dict:
    """Convenience wrapper: generates all comparison figures for one
    image in one call. Returns a dict of {figure_type: saved_path}.
    `detail` is optional so this still works for callers that don't have
    a detail map to pass."""
    figures = {
        "before_after": plot_before_after(raw_rgb, enhanced_rgb, image_name),
        "histogram": plot_histogram_comparison(gray_before, gray_after, image_name),
        "clahe": plot_clahe_comparison(resized_rgb, enhanced_rgb, image_name),
        "edges": plot_edge_comparison(sobel, canny, image_name),
    }
    if detail is not None:
        figures["detail"] = plot_detail_comparison(gray_after, detail, image_name)
    return figures
