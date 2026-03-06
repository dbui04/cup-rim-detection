import cv2
import matplotlib.pyplot as plt
import numpy as np

# Load the image and create copies
image_path = "cup/image.jpg"  # <-- Make sure this path is correct
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"Image not found at '{image_path}'")

output_image = image_bgr.copy()
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# 1. Pre-process Image
image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
# Morphological opening to remove small noise before blurring
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
image_open = cv2.morphologyEx(image_gray, cv2.MORPH_OPEN, kernel, iterations=1)
# Blur the opened image
image_preprocessed = cv2.GaussianBlur(image_open, (7, 7), 0)
# Morphological gradient (after opening; highlights transitions)
morph_gradient = cv2.morphologyEx(image_open, cv2.MORPH_GRADIENT, kernel, iterations=1)
# Threshold gradient to suppress weak responses (Otsu)
_, morph_grad_thresh = cv2.threshold(
    morph_gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
# Canny on thresholded morphological gradient (to compare edge quality)
gradient_canny = cv2.Canny(morph_grad_thresh, 20, 100)

# 2. Find Edges (run Canny on the preprocessed image)
edges = cv2.Canny(cv2.GaussianBlur(image_gray, (7, 7), 0), 27, 100)

# --- STAGE 1: Find the Cup Brim ---
contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if not contours:
    raise ValueError("No contours found in the image. Adjust Canny thresholds.")
largest_contour = max(contours, key=cv2.contourArea)

if len(largest_contour) >= 5:
    brim_ellipse = cv2.fitEllipse(largest_contour)
else:
    raise ValueError("Largest contour has fewer than 5 points. Cannot fit ellipse.")

# --- STAGE 2: Find the Liquid Surface Inside the Brim ---

# 3. Create a mask from the brim ellipse to isolate the interior
brim_mask = np.zeros(image_gray.shape, dtype=np.uint8)
center, axes, angle = brim_ellipse
# Shrink the axes to avoid the brim's edge
shrunk_axes = (max(0, axes[0] - 30), max(0, axes[1] - 30))
shrunk_ellipse = (center, shrunk_axes, angle)
cv2.ellipse(brim_mask, shrunk_ellipse, 255, -1)

# 4. Isolate edges that are ONLY inside the brim mask
masked_edges = cv2.bitwise_and(edges, edges, mask=brim_mask)

# Hit-or-miss inside brim area (on masked edge map)
# Prepare binary (0/1) version for MORPH_HITMISS
interior_binary = (masked_edges > 0).astype(np.uint8)
# Structuring element: 1 = foreground, -1 = don't care, 0 = background
hitmiss_kernel = np.array([[0, -1, 0], [-1, 1, -1], [0, -1, 0]], dtype=np.int8)
hitmiss_raw = cv2.morphologyEx(interior_binary, cv2.MORPH_HITMISS, hitmiss_kernel)
# Scale to 0/255 for display
hitmiss_display = (hitmiss_raw * 255).astype(np.uint8)

# 5. Find contours on the masked edges
liquid_contours, _ = cv2.findContours(
    masked_edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
)

# --- Visualization ---


# Draw the main brim ellipse in blue and inner (shrunken) brim in brown
cv2.ellipse(output_image, brim_ellipse, (255, 0, 0), 2)  # Blue in BGR (outer brim)
cv2.ellipse(
    output_image, shrunk_ellipse, (42, 42, 165), 2
)  # Brown inner brim (mask boundary)


# MODIFICATION: Loop through all liquid contours, filter, rank, and draw them
brim_center = np.array(center)
brim_axes = np.array(axes)
brim_angle = angle
tol_angle = 10.0  # degrees  # center distance check removed


best = None
best_score = float("inf")
fitted_candidates = []  # Store (center, axes, angle, status) for all fitted ellipses

if liquid_contours:
    total = len(liquid_contours)
    accepted = 0
    rejected_few_points = 0
    rejected_small_area = 0
    rejected_geometry = 0

    print(f"Found {total} potential contours inside the brim.")
    contour_colors = [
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
    for idx, contour in enumerate(liquid_contours):
        area = cv2.contourArea(contour)
        # Visualize and count rejections
        if len(contour) < 5:
            rejected_few_points += 1
            # Skip drawing contours with fewer than 5 points
            continue
        if area <= 0:
            rejected_small_area += 1
            # Draw rejected contour in its unique color (too small area)
            color = contour_colors[idx % len(contour_colors)]
            cv2.drawContours(output_image, [contour], -1, color, 1)
            continue

        # Assign unique color for this contour (used for either ellipse or rejection)
        color = contour_colors[idx % len(contour_colors)]
        # Fit ellipse and apply geometric constraints
        lc, laxes, langle = cv2.fitEllipse(contour)
        lc = np.array(lc)

        center_delta = np.linalg.norm(lc - brim_center)
        angle_delta = abs(langle - brim_angle)
        if angle_delta > 90:
            angle_delta = 180 - angle_delta

        rejection_reason = None
        if laxes[0] > brim_axes[0] or laxes[1] > brim_axes[1]:
            rejected_geometry += 1
            rejection_reason = "rejected_size"
        elif angle_delta > tol_angle:
            rejected_geometry += 1
            rejection_reason = "rejected_angle"
        if rejection_reason is not None:
            cv2.drawContours(output_image, [contour], -1, color, 1)
            fitted_candidates.append((lc, laxes, langle, rejection_reason))
            continue

        # Draw accepted ellipse in its unique color
        cv2.ellipse(output_image, (tuple(lc), tuple(laxes), langle), color, 2)
        accepted += 1
        fitted_candidates.append((lc, laxes, langle, "accepted"))

        # Rank candidate (center distance removed from scoring)
        score = (
            (angle_delta / max(tol_angle, 1e-6)) ** 2
            + (laxes[0] / brim_axes[0]) ** 2
            + (laxes[1] / brim_axes[1]) ** 2
        )
        if score < best_score:
            best_score = score
            best = (lc, laxes, langle)

    print(
        f"Accepted {accepted}/{total} contours as liquid ellipses "
        f"(rejected: few_points={rejected_few_points}, small_area={rejected_small_area}, "
        f"geometry={rejected_geometry})."
    )
else:
    print("Found 0 potential contours inside the brim.")

# Highlight the best candidate in green
if best is not None:
    cv2.ellipse(output_image, (tuple(best[0]), tuple(best[1]), best[2]), (0, 255, 0), 3)
    print("Highlighted best liquid ellipse (green).")
    # Update status in fitted_candidates to 'best'
    for i, (c_center, c_axes, c_angle, status) in enumerate(fitted_candidates):
        if (
            abs(c_center[0] - best[0][0]) < 1e-3
            and abs(c_center[1] - best[0][1]) < 1e-3
            and abs(c_angle - best[2]) < 1e-3
        ):
            fitted_candidates[i] = (c_center, c_axes, c_angle, "best")
            break

# Build separate image containing all fitted ellipses (accepted, rejected, best)
ellipses_image = image_bgr.copy()
cv2.ellipse(ellipses_image, brim_ellipse, (255, 0, 0), 2)
for c_center, c_axes, c_angle, status in fitted_candidates:
    color = (0, 0, 255)
    thickness = 2
    if status == "best":
        color = (0, 255, 0)
        thickness = 3
    elif status.startswith("rejected"):
        color = (0, 255, 255)
        thickness = 1
    # Draw ellipse
    cv2.ellipse(
        ellipses_image, (tuple(c_center), tuple(c_axes), c_angle), color, thickness
    )
    # Mark ellipse center
    cv2.circle(
        ellipses_image,
        (int(c_center[0]), int(c_center[1])),
        3,
        color,
        -1,
    )

# Build image with all liquid contours, their centers, and distance to brim center
contour_centers_image = image_bgr.copy()
cv2.ellipse(contour_centers_image, brim_ellipse, (255, 0, 0), 2)
if liquid_contours:
    for idx, contour in enumerate(liquid_contours):
        cv2.drawContours(contour_centers_image, [contour], -1, (255, 255, 255), 1)
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = contour[0, 0]
        cv2.circle(contour_centers_image, (cx, cy), 3, (0, 255, 255), -1)
        dist = float(np.linalg.norm(np.array([cx, cy]) - brim_center))
        cv2.putText(
            contour_centers_image,
            f"{idx}:{dist:.1f}",
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

# Display the results
fig, axes = plt.subplots(
    3, 4, figsize=(40, 18)
)  # 3 rows x 4 columns layout (added Hit-or-Miss panel)
ax = axes.ravel()

# Panel 0: Original
ax[0].imshow(image_rgb)
ax[0].set_title("Original Image", fontsize=10)

# Panel 1: Preprocessed (Opening + Blur)
ax[1].imshow(image_preprocessed, cmap="gray")
ax[1].set_title("Preprocessed (Open+Blur)", fontsize=10)

# Panel 2: Raw Canny on Preprocessed
ax[2].imshow(edges, cmap="gray")
ax[2].set_title("Canny (Preprocessed)", fontsize=10)

# Panel 3: Masked interior edges
ax[3].imshow(masked_edges, cmap="gray")
ax[3].set_title("Edges Inside Brim Area", fontsize=10)

# Panel 4: Annotated main output
ax[4].imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
ax[4].set_title(
    "Brim (Blue), Inner Brim (Brown), Liquid Contours (Unique Colors), Best (Green)",
    fontsize=9,
)

# Panel 5: All fitted ellipses (with centers)
ax[5].imshow(cv2.cvtColor(ellipses_image, cv2.COLOR_BGR2RGB))
ax[5].set_title(
    "All Fitted Liquid Ellipses (Best=Green, Accepted=Red, Rejected=Yellow)", fontsize=9
)

# Panel 6: Contour centers & distances
ax[6].imshow(cv2.cvtColor(contour_centers_image, cv2.COLOR_BGR2RGB))
ax[6].set_title("Liquid Contours Centers & Distance (px)", fontsize=10)

# Panel 7: Morphological Gradient
ax[7].imshow(morph_gradient, cmap="gray")
ax[7].set_title("Morphological Gradient", fontsize=10)

# Panel 8: Canny on Morphological Gradient
ax[8].imshow(gradient_canny, cmap="gray")
ax[8].set_title("Canny on Thresholded Morph Gradient", fontsize=10)

# Panel 9: Hit-or-Miss inside brim
ax[9].imshow(hitmiss_display, cmap="gray")
ax[9].set_title("Hit-or-Miss (Interior)", fontsize=10)

# Remove axes for all panels
for a in ax:
    a.set_axis_off()

plt.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.2)
plt.show()
