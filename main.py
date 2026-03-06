# fill_from_seg_ellipse_scored.py
import argparse
import math
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


# ---------- helpers ----------
def build_fullsize_mask(img_h, img_w, mask_tensor):
    """Upsample YOLO mask tensor to full image size as uint8 {0,255}."""
    m = (mask_tensor.cpu().numpy() > 0.5).astype(np.uint8) * 255
    return cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)


def mask_boundary(mask_uint8, ksz=5):
    """Thin boundary from a binary mask using morphological gradient."""
    k = np.ones((ksz, ksz), np.uint8)
    return cv2.morphologyEx(mask_uint8, cv2.MORPH_GRADIENT, k)


def make_ellipse_band(shape_hw, ellipse, scale_outer=1.00, scale_inner=0.92):
    """Create a thin ring around an ellipse for IoU/support scoring."""
    H, W = shape_hw
    (cx, cy), (MA, ma), ang = ellipse
    outer = np.zeros((H, W), np.uint8)
    inner = np.zeros((H, W), np.uint8)
    cv2.ellipse(outer, ((cx, cy), (MA * scale_outer, ma * scale_outer), ang), 255, -1)
    cv2.ellipse(inner, ((cx, cy), (MA * scale_inner, ma * scale_inner), ang), 255, -1)
    return cv2.subtract(outer, inner)


def pick_best_ellipse_from_boundary(
    boundary,
    cup_mask,
    top_frac=0.85,
    min_pts=30,
    angle_tol_deg=35,
    min_ar=0.35,
    band_scales=(1.00, 0.92),
):
    """
    Score candidate ellipses by:
      - IoU with a cup 'rim band' (outer - eroded) in the upper band,
      - boundary support along the ellipse band,
      - angle prior (prefer near-horizontal),
      - center height prior (higher in upper band),
      - aspect ratio sanity.
    Returns: (best_ellipse or None, debug_dict)
    """
    H, W = boundary.shape[:2]

    # Rim band from cup mask (outer minus eroded inner), then restrict to upper band
    outer = cup_mask
    inner = cv2.erode(outer, np.ones((9, 9), np.uint8), 1)
    rim_band = cv2.subtract(outer, inner)
    top = np.zeros_like(rim_band)
    top[: int(top_frac * H), :] = 255
    rim_top = cv2.bitwise_and(rim_band, rim_band, mask=top)

    # Candidates: boundary points in upper band
    cand = cv2.bitwise_and(boundary, boundary, mask=top)
    contours, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    best, best_score = None, -1.0
    dbg = {"candidates": [], "rim_top": rim_top}

    for cnt in contours:
        if len(cnt) < min_pts:
            continue
        try:
            e = cv2.fitEllipse(cnt)  # ((cx,cy),(MA,ma),angle_deg)
        except cv2.error:
            continue

        (cx, cy), (MA, ma), ang = e
        if not (0.05 * H < cy < top_frac * H):  # center height prior
            continue
        if MA <= 0 or ma <= 0:
            continue
        ar = min(MA, ma) / max(MA, ma)  # aspect ratio sanity
        if ar < min_ar:
            continue

        eband = make_ellipse_band((H, W), e, *band_scales)
        inter = cv2.bitwise_and(eband, rim_top)
        union = cv2.bitwise_or(eband, rim_top)
        iou = inter.sum() / (union.sum() + 1e-6)

        support = inter.sum() / (
            eband.sum() + 1e-6
        )  # fraction of ellipse ring supported by rim band
        dang = min(abs(ang % 180), abs((ang % 180) - 180))  # 0..90
        angle_score = max(0.0, 1.0 - dang / angle_tol_deg)
        center_score = max(0.0, min(1.0, 1.0 - cy / (top_frac * H)))

        score = 0.60 * iou + 0.25 * support + 0.10 * angle_score + 0.05 * center_score

        dbg["candidates"].append(
            {
                "ellipse": e,
                "iou": float(iou),
                "support": float(support),
                "angle_score": float(angle_score),
                "center_score": float(center_score),
                "score": float(score),
            }
        )

        if score > best_score:
            best, best_score = e, score

    # Fallback: largest ellipse in the upper band if scoring yielded nothing
    if best is None:
        area_max, largest = -1.0, None
        for cnt in contours:
            if len(cnt) < min_pts:
                continue
            try:
                e = cv2.fitEllipse(cnt)
            except cv2.error:
                continue
            (cx, cy), (MA, ma), ang = e
            if not (0.05 * H < cy < top_frac * H):
                continue
            area = math.pi * (MA / 2) * (ma / 2)
            if area > area_max:
                area_max, largest = area, e
        best = largest

    return best, dbg


# ---------- core: fill % using ellipse derived from seg boundary ----------
def estimate_fill_from_seg_ellipse_scored(
    crop_bgr,
    cup_mask,
    show=True,
    save_path=None,
    top_frac=0.85,
    band_scales=(1.00, 0.92),
    ellipse_scale_for_opening=1.00,
):
    """
    1) Boundary from seg mask -> score and pick OUTER rim ellipse in upper band
    2) Opening mask = filled ellipse (optionally scaled)
    3) LAB ΔE vs top reference -> Otsu threshold *inside the opening*
    4) fill = liquid_area / opening_area
    """
    H, W = cup_mask.shape[:2]
    vis = crop_bgr.copy()

    # 1) boundary + best ellipse
    boundary = mask_boundary(cup_mask, ksz=5)
    best_ellipse, debug = pick_best_ellipse_from_boundary(
        boundary, cup_mask, top_frac=top_frac, band_scales=band_scales
    )

    # 2) opening mask from best ellipse (fallback to cup area)
    if best_ellipse is not None:
        (cx, cy), (MA, ma), ang = best_ellipse
        opening = np.zeros_like(cup_mask)
        cv2.ellipse(
            opening,
            (
                (cx, cy),
                (MA * ellipse_scale_for_opening, ma * ellipse_scale_for_opening),
                ang,
            ),
            255,
            -1,
        )
        opening = cv2.bitwise_and(opening, cup_mask)  # stay within cup region
        cv2.ellipse(vis, best_ellipse, (255, 0, 0), 2)  # draw selected rim
    else:
        opening = cup_mask.copy()

    # 3) ΔE segmentation inside opening
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    top_band = np.zeros_like(opening)
    top_band[: int(0.15 * H), :] = 255
    ref_mask = cv2.bitwise_and(opening, top_band)
    ref = lab[ref_mask > 0].reshape(-1, 3)
    if ref.size == 0:
        ref = lab[opening > 0].reshape(-1, 3)
    ref_mean = ref.mean(axis=0)

    de = np.linalg.norm(lab - ref_mean, axis=-1)
    de = (255 * (de / (de.max() + 1e-6))).astype(np.uint8)
    de_open = cv2.bitwise_and(de, de, mask=opening)

    flat = de_open[opening > 0]
    if flat.size == 0:
        fill = 0.0
        liquid = np.zeros_like(opening)
    else:
        t, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        liquid = np.zeros_like(opening, dtype=np.uint8)
        liquid[(de_open >= t) & (opening > 0)] = 255
        # clean up
        liquid = cv2.morphologyEx(liquid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        liquid = cv2.medianBlur(liquid, 5)
        fill = float((liquid > 0).sum()) / float(max((opening > 0).sum(), 1))

    # 4) debug panels
    if show or save_path:
        plt.figure(figsize=(12, 6))
        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        plt.title("Crop")
        plt.axis("off")
        plt.subplot(2, 3, 2)
        plt.imshow(cup_mask, cmap="gray")
        plt.title("Cup mask")
        plt.axis("off")
        plt.subplot(2, 3, 3)
        plt.imshow(boundary, cmap="gray")
        plt.title("Mask boundary")
        plt.axis("off")
        plt.subplot(2, 3, 4)
        plt.imshow(opening, cmap="gray")
        plt.title("Opening (ellipse)")
        plt.axis("off")
        plt.subplot(2, 3, 5)
        plt.imshow(de_open, cmap="magma")
        plt.title("ΔE (opening)")
        plt.axis("off")
        plt.subplot(2, 3, 6)
        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        plt.title(f"Fill ≈ {fill * 100:.1f}%")
        plt.axis("off")
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches="tight", dpi=220)
        plt.show()
        plt.close()

    return fill, vis, opening, debug


# ---------- YOLO seg + per-cup processing ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="yolo11n-seg.pt")
    ap.add_argument("--device", default="cpu")  # cpu | cuda | mps
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--outdir", default="out_seg_scored")
    ap.add_argument(
        "--top-frac", type=float, default=0.85, help="upper band to search rim"
    )
    ap.add_argument(
        "--ellipse-scale",
        type=float,
        default=1.00,
        help="opening scale (1.0 = outer rim)",
    )
    ap.add_argument(
        "--band-scales",
        type=float,
        nargs=2,
        default=(1.00, 0.92),
        help="ellipse ring outer,inner scales for scoring (IoU/support)",
    )
    args = ap.parse_args()

    model = YOLO(args.model)
    res = model(args.image, device=args.device, conf=args.conf)[0]
    H, W = res.orig_img.shape[:2]
    names = (
        res.names
        if isinstance(res.names, dict)
        else {i: n for i, n in enumerate(res.names)}
    )

    out = res.orig_img.copy()
    cups = 0
    os.makedirs(args.outdir, exist_ok=True)

    if res.masks is None or len(res.boxes) == 0:
        print("No instances found.")
        return

    for i, box in enumerate(res.boxes):
        cls = int(box.cls.item())
        if names.get(cls, "") != "cup":
            continue

        full = build_fullsize_mask(H, W, res.masks.data[i])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = res.orig_img[y1:y2, x1:x2]
        cup_mask = full[y1:y2, x1:x2]

        panel = os.path.join(args.outdir, f"cup_{cups:02d}_panel.png")
        fill, vis, opening, debug = estimate_fill_from_seg_ellipse_scored(
            crop,
            cup_mask,
            show=True,
            save_path=panel,
            top_frac=args.top_frac,
            band_scales=tuple(args.band_scales),
            ellipse_scale_for_opening=args.ellipse_scale,
        )

        cv2.rectangle(out, (x1, y1), (x2, y2), (36, 255, 12), 2)
        cv2.putText(
            out,
            f"{fill * 100:.1f}%",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (36, 255, 12),
            2,
        )
        cups += 1

    overlay_path = os.path.join(args.outdir, "overlay.jpg")
    cv2.imwrite(overlay_path, out)
    print(f"Processed {cups} cup(s). Saved overlay: {overlay_path}")


if __name__ == "__main__":
    main()
