import argparse
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------
# Helper geometry/analysis utils
# ----------------------------


def sample_ellipse_points(center, axes, angle_deg, n_samples=720):
    cx, cy = center
    a = axes[0] / 2.0
    b = axes[1] / 2.0
    if a <= 0 or b <= 0:
        return np.empty((0, 2), dtype=np.float32)
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    t = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    ex = a * np.cos(t)
    ey = b * np.sin(t)
    rx = ex * cos_t - ey * sin_t
    ry = ex * sin_t + ey * cos_t
    pts = np.stack([cx + rx, cy + ry], axis=1)
    return pts.astype(np.float32)


def point_inside_ellipse(pt, center, axes, angle_deg):
    cx, cy = center
    a = axes[0] / 2.0
    b = axes[1] / 2.0
    if a <= 0 or b <= 0:
        return False
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x = pt[0] - cx
    y = pt[1] - cy
    xr = x * cos_t + y * sin_t
    yr = -x * sin_t + y * cos_t
    val = (xr / a) ** 2 + (yr / b) ** 2
    return val <= 1.0 + 1e-6


def clip_ellipse_to_brim(liquid_ellipse, brim_ellipse, brim_shape):
    """
    Precise polygonal intersection between candidate (liquid) ellipse and brim ellipse using raster masks.

    Returns:
      polygon_pts (Nx2 float32): polygon of the intersection (or ellipse perimeter samples if fully inside).
      inside_fraction (0..1): fraction of sampled ellipse perimeter inside brim.
      full_inside (bool): True if ellipse is effectively completely inside brim.
    """
    (lc, laxes, lang) = liquid_ellipse
    (bc, baxes, bang) = brim_ellipse

    # Perimeter samples for inside_fraction
    samples = sample_ellipse_points(lc, laxes, lang, n_samples=720)
    if samples.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32), 0.0, False

    inside_mask_flags = np.array(
        [point_inside_ellipse(p, bc, baxes, bang) for p in samples], dtype=bool
    )
    inside_fraction = inside_mask_flags.sum() / float(samples.shape[0])
    full_inside = inside_fraction > 0.999

    if full_inside:
        return samples.astype(np.float32), inside_fraction, True

    # Raster intersection
    h, w = brim_shape
    brim_mask_full = np.zeros((h, w), dtype=np.uint8)
    liquid_mask_full = np.zeros((h, w), dtype=np.uint8)

    cv2.ellipse(
        brim_mask_full,
        (tuple(bc), tuple(baxes), bang),
        255,
        -1,
    )
    cv2.ellipse(
        liquid_mask_full,
        (tuple(lc), tuple(laxes), lang),
        255,
        -1,
    )

    intersection = cv2.bitwise_and(brim_mask_full, liquid_mask_full)

    contours_int, _ = cv2.findContours(
        intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours_int:
        return np.empty((0, 2), dtype=np.float32), inside_fraction, False

    largest_int = max(contours_int, key=cv2.contourArea)
    if largest_int.shape[0] < 3:
        return np.empty((0, 2), dtype=np.float32), inside_fraction, False

    poly = largest_int.reshape(-1, 2).astype(np.float32)
    return poly, inside_fraction, False


def polygon_area(points):
    if points is None or len(points) < 3:
        return 0.0
    pts = points.reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ellipse_full_area(axes):
    return np.pi * (axes[0] / 2.0) * (axes[1] / 2.0)


def color_uniformity_score_lab_ab(image_bgr, polygon_pts):
    """
    Higher score for more uniform chroma (lower variance in Lab a+b channels).
    Converts region pixels to Lab, ignores L (lightness).
    Returns bounded inverse-variance style metric in (0,1].
    """
    if polygon_pts.shape[0] < 3:
        return 0.0
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [polygon_pts.astype(np.int32)], 255)
    pixels = image_bgr[mask == 255]
    if pixels.size == 0:
        return 0.0
    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(
        -1, 3
    )
    ab = lab_pixels[:, 1:3].astype(np.float32)
    var_ab = ab.var(axis=0).mean()
    k = 1.0 / 800.0  # tune if needed
    return 1.0 / (1.0 + k * var_ab)


def composite_score(area_norm, uniformity):
    """
    Combine metrics (no inside_fraction influence):
      - area_norm: (candidate_area / brim_area)
      - uniformity: (0..1)
    Final score = 0.55*area_norm + 0.45*uniformity
    """
    w_area = 0.55
    w_uniform = 0.45
    return w_area * area_norm + w_uniform * uniformity


# ----------------------------
# Core processing for one image (crop)
# ----------------------------


def process_image(image_bgr, tag="crop"):
    """
    Run brim detection and liquid-region scoring pipeline on a single image (BGR).
    Produces a figure showing main stages and prints candidate metrics.
    """
    if image_bgr is None or image_bgr.size == 0:
        print(f"[{tag}] Empty image.")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Preprocess
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    image_open = cv2.morphologyEx(image_gray, cv2.MORPH_OPEN, kernel, iterations=1)
    image_preprocessed = cv2.GaussianBlur(image_open, (7, 7), 0)

    # Edge map for brim detection
    edges = cv2.Canny(cv2.GaussianBlur(image_gray, (7, 7), 0), 27, 100)

    # External contours
    contours, _ = cv2.findContours(
        edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        print(f"[{tag}] No contours found for brim detection.")
        return

    # Sort topmost-first
    h, w = image_gray.shape[:2]
    sorted_contours = sorted(
        contours,
        key=lambda c: c[:, :, 1].min() if c is not None and len(c) > 0 else h,
    )

    # Fit brim ellipse using top-band subset points; ensure non-overflow
    brim_ellipse = None
    discarded_few_points = 0
    discarded_overflow = 0
    for c in sorted_contours:
        if len(c) < 5:
            discarded_few_points += 1
            continue
        e = cv2.fitEllipse(c)
        (center_brim, (maj, minr), ang) = e
        poly_pts = cv2.ellipse2Poly(
            (int(round(center_brim[0])), int(round(center_brim[1]))),
            (int(round(maj / 2.0)), int(round(minr / 2.0))),
            int(round(ang)),
            0,
            360,
            5,
        )
        if (
            poly_pts.size == 0
            or poly_pts[:, 0].min() < 0
            or poly_pts[:, 1].min() < 0
            or poly_pts[:, 0].max() >= w
            or poly_pts[:, 1].max() >= h
        ):
            discarded_overflow += 1
            continue

        brim_ellipse = e
        break

    if brim_ellipse is None:
        print(
            f"[{tag}] No valid non-overflowing brim ellipse found. "
            f"Discarded few_points={discarded_few_points}, overflow={discarded_overflow}"
        )
        return

    # Visualize brim contours
    brim_contours_image = image_bgr.copy()
    for i, c in enumerate(contours):
        color = (int(37 * i) % 256, int(97 * i) % 256, int(173 * i) % 256)
        cv2.drawContours(brim_contours_image, [c], -1, color, 1)
    # Draw the selected brim ellipse in blue
    cv2.ellipse(brim_contours_image, brim_ellipse, (255, 0, 0), 2)
    # Brim center marker removed
    # Using full contour for brim fit; subset point visualization removed

    # Shrink brim into interior ellipse (percentage-based, robust to scale)
    center, axes, angle = brim_ellipse
    shrink_ratio = 0.06
    shrunk_axes = (
        max(1.0, axes[0] * (1.0 - shrink_ratio)),
        max(1.0, axes[1] * (1.0 - shrink_ratio)),
    )
    shrunk_ellipse = (center, shrunk_axes, angle)

    # Build interior mask
    brim_mask = np.zeros(image_gray.shape, dtype=np.uint8)
    cv2.ellipse(brim_mask, shrunk_ellipse, 255, -1)

    # Masked edges for interior
    masked_edges = cv2.bitwise_and(edges, edges, mask=brim_mask)

    # Candidate liquid regions from interior edge contours
    liquid_contours, _ = cv2.findContours(
        masked_edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    # Annotated outputs
    output_image = image_bgr.copy()
    # Draw brim and inner brim
    cv2.ellipse(output_image, brim_ellipse, (255, 0, 0), 2)  # outer brim blue
    cv2.ellipse(output_image, shrunk_ellipse, (42, 42, 165), 2)  # inner brim brown
    # Brim center marker removed
    # Using full contour for brim fit; subset point visualization removed

    candidate_regions = []
    brim_area_est = ellipse_full_area(axes)
    color_cycle = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 255),
        (255, 128, 0),
        (0, 128, 255),
        (128, 255, 0),
    ]

    if liquid_contours:
        print(f"[{tag}] Found {len(liquid_contours)} interior contours.")
        for idx, contour in enumerate(liquid_contours):
            if len(contour) < 5:
                continue
            if cv2.contourArea(contour) <= 0:
                continue

            # Fit liquid ellipse to contour
            liquid_ellipse = cv2.fitEllipse(contour)
            lc, laxes, lang = liquid_ellipse

            # Clip liquid ellipse to interior brim (shrunk)
            clipped_polygon, inside_fraction, full_inside = clip_ellipse_to_brim(
                liquid_ellipse, shrunk_ellipse, image_gray.shape
            )

            if full_inside:
                candidate_area = ellipse_full_area(laxes)
                polygon_display_pts = sample_ellipse_points(
                    lc, laxes, lang, 180
                ).astype(np.int32)
            else:
                candidate_area = polygon_area(clipped_polygon)
                polygon_display_pts = clipped_polygon.astype(np.int32)
                if candidate_area <= 1.0 or polygon_display_pts.shape[0] < 3:
                    continue

            area_norm = candidate_area / max(1e-6, brim_area_est)
            uniformity = color_uniformity_score_lab_ab(image_bgr, polygon_display_pts)
            score = composite_score(area_norm, uniformity)

            candidate_regions.append(
                dict(
                    liquid_ellipse=liquid_ellipse,
                    clipped_pts=polygon_display_pts,
                    full_inside=full_inside,
                    area=candidate_area,
                    area_norm=area_norm,
                    uniformity=uniformity,
                    inside_fraction=inside_fraction,
                    score=score,
                    color=color_cycle[idx % len(color_cycle)],
                )
            )

    # Rank and draw candidates
    candidate_regions.sort(key=lambda d: d["score"], reverse=True)
    if candidate_regions:
        print(f"[{tag}] CANDIDATE LIQUID REGIONS (sorted by score desc):")
        print(" idx | area(px) | area_norm | uniformity | inside_frac | score")
        for i, c in enumerate(candidate_regions):
            print(
                f"{i:3d} | {c['area']:8.1f} | {c['area_norm']:9.4f} | "
                f"{c['uniformity']:10.4f} | {c['inside_fraction']:11.4f} | {c['score']:6.4f}"
            )

    for i, c in enumerate(candidate_regions):
        poly = c["clipped_pts"].reshape(-1, 1, 2)
        cv2.polylines(
            output_image,
            [poly],
            isClosed=True,
            color=c["color"],
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        pts = c["clipped_pts"]
        if pts.shape[0] >= 3:
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(
                output_image,
                str(i),
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                c["color"],
                1,
                cv2.LINE_AA,
            )

    if candidate_regions:
        best = candidate_regions[0]
        cv2.polylines(
            output_image,
            [best["clipped_pts"].reshape(-1, 1, 2)],
            isClosed=True,
            color=(0, 255, 0),
            thickness=3,
            lineType=cv2.LINE_AA,
        )
        pts = best["clipped_pts"]
        if pts.shape[0] >= 3:
            cx = int(np.mean(pts[:, 0]))
            cy = int(np.mean(pts[:, 1]))
            cv2.putText(
                output_image,
                "BEST",
                (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        print(
            f"[{tag}] BEST LIQUID REGION: "
            f"area={best['area']:.1f} (norm={best['area_norm']:.3f}), "
            f"uniformity={best['uniformity']:.3f}, inside_frac={best['inside_fraction']:.3f}, "
            f"score={best['score']:.3f}"
        )
    else:
        print(f"[{tag}] No liquid candidates found.")

    # Build brim-detection contour visualization
    # Panel layout: 2 rows x 3 cols: Original, Preprocessed, Canny, Brim Contours, Masked Edges, Annotated
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax = axes.ravel()

    ax[0].imshow(image_rgb)
    ax[0].set_title(f"{tag} - Original", fontsize=10)

    ax[1].imshow(image_preprocessed, cmap="gray")
    ax[1].set_title(f"{tag} - Preprocessed (Open+Blur)", fontsize=10)

    ax[2].imshow(edges, cmap="gray")
    ax[2].set_title(f"{tag} - Canny", fontsize=10)

    ax[3].imshow(cv2.cvtColor(brim_contours_image, cv2.COLOR_BGR2RGB))
    ax[3].set_title(f"{tag} - Brim Detection Contours", fontsize=10)

    ax[4].imshow(masked_edges, cmap="gray")
    ax[4].set_title(f"{tag} - Edges Inside Brim", fontsize=10)

    ax[5].imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
    ax[5].set_title(f"{tag} - Annotated (Brim, Regions, Best)", fontsize=10)

    for a in ax:
        a.set_axis_off()

    plt.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.2)
    plt.show()


# ----------------------------
# Segmentation + per-crop processing
# ----------------------------


def run_segmentation_and_process(
    image_path: str,
    model_path: str = "yolo11n-seg.pt",
    class_filter: str | None = "cup",
):
    """
    Run YOLO segmentation on the original image and process only detected cup crops.
    Saves crops to a temporary directory and processes each in-memory.
    """
    # Load source image (BGR) for reference
    src = cv2.imread(image_path)
    if src is None:
        raise FileNotFoundError(f"Image not found at '{image_path}'")

    try:
        from ultralytics import YOLO
    except Exception:
        print(
            "Ultralytics is not available. Please install 'ultralytics' to use segmentation."
        )
        raise

    model = YOLO(model_path)

    # Predict
    results = model.predict(image_path, verbose=False)

    total_crops = 0
    with tempfile.TemporaryDirectory(prefix="cups_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        for r in results:
            # Ensure masks and boxes exist
            if getattr(r, "masks", None) is None or getattr(r, "boxes", None) is None:
                continue
            masks_xy = getattr(r.masks, "xy", None)
            if masks_xy is None:
                continue
            boxes_xyxy = r.boxes.xyxy.cpu().numpy().astype(np.int32)
            cls_indices = (
                r.boxes.cls.cpu().numpy().astype(int)
                if r.boxes.cls is not None
                else None
            )
            names_map = getattr(r, "names", None)

            for i, poly_xy in enumerate(masks_xy):
                # Determine label if available
                label = None
                if (
                    cls_indices is not None
                    and names_map is not None
                    and len(names_map) > 0
                ):
                    label_idx = int(cls_indices[i])
                    if isinstance(names_map, dict):
                        label = names_map.get(label_idx, None)
                    elif isinstance(names_map, (list, tuple)):
                        label = (
                            names_map[label_idx]
                            if 0 <= label_idx < len(names_map)
                            else None
                        )

                # Filter by class name if requested
                if class_filter is not None:
                    if label is None or label.lower() != class_filter.lower():
                        continue

                # Build mask
                b_mask = np.zeros(src.shape[:2], np.uint8)
                contour = np.array(poly_xy, dtype=np.int32).reshape(-1, 1, 2)
                cv2.drawContours(b_mask, [contour], -1, 255, cv2.FILLED)

                # Isolate and crop by bbox
                x1, y1, x2, y2 = boxes_xyxy[i].tolist()
                x1 = max(0, min(src.shape[1] - 1, x1))
                y1 = max(0, min(src.shape[0] - 1, y1))
                x2 = max(0, min(src.shape[1], x2))
                y2 = max(0, min(src.shape[0], y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                crop_bgr = src[y1:y2, x1:x2]
                if crop_bgr is None or crop_bgr.size == 0:
                    continue

                # Save crop to temp directory
                crop_name = f"cup_{total_crops:03d}.png"
                crop_path = tmpdir_path / crop_name
                cv2.imwrite(str(crop_path), crop_bgr)

                print(
                    f"[seg] Saved crop #{total_crops} to: {crop_path} (label={label})"
                )
                total_crops += 1

                # Process crop
                process_image(crop_bgr, tag=f"cup-{total_crops:03d}")

        if total_crops == 0:
            print(
                "[seg] No crops saved (no matching segments). If filtering by class, try disabling or check labels."
            )


# ----------------------------
# CLI
# ----------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Segment cups and run ocv_test pipeline on each crop."
    )
    parser.add_argument(
        "--image", "-i", required=True, help="Path to the original image."
    )
    parser.add_argument(
        "--model", "-m", default="yolo11n-seg.pt", help="YOLO segmentation model path."
    )
    parser.add_argument(
        "--class",
        dest="class_filter",
        default="cup",
        help="Filter by class name (default: cup). Use '' or None to disable.",
    )
    args = parser.parse_args()

    class_filter = (
        args.class_filter
        if args.class_filter not in ("", "none", "None", None)
        else None
    )
    run_segmentation_and_process(
        args.image, model_path=args.model, class_filter=class_filter
    )


if __name__ == "__main__":
    main()
