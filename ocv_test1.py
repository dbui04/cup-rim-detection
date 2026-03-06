import cv2
import matplotlib.pyplot as plt
import numpy as np

# Load the image and create copies
image_path = "cup/im4.jpg"  # <-- Make sure this path is correct
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"Image not found at '{image_path}'")

output_image = image_bgr.copy()
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# 1. Pre-process Image
image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
image_blur = cv2.GaussianBlur(image_gray, (7, 7), 0)

# 2. Find Edges
edges = cv2.Canny(image_blur, 20, 100)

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
shrunk_axes = (max(0, axes[0] - 10), max(0, axes[1] - 10))
shrunk_ellipse = (center, shrunk_axes, angle)
cv2.ellipse(brim_mask, shrunk_ellipse, 255, -1)

# 4. Isolate edges that are ONLY inside the brim mask
masked_edges = cv2.bitwise_and(edges, edges, mask=brim_mask)

# 5. Find contours on the masked edges
liquid_contours, _ = cv2.findContours(
    masked_edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
)

# --- Visualization ---

# Draw the main brim ellipse in blue
cv2.ellipse(output_image, brim_ellipse, (255, 0, 0), 2)  # Blue in BGR


# MODIFICATION: Loop through all liquid contours, filter, rank, and draw them
brim_center = np.array(center)
brim_axes = np.array(axes)
brim_angle = angle
center_distance_factor = 0.01  # fraction of minor diameter allowed for center offset
tol_center = center_distance_factor * min(brim_axes)
tol_angle = 10.0  # degrees


best = None
best_score = float("inf")
fitted_candidates = []  # Store (center, axes, angle, status) for all fitted ellipses

if liquid_contours:
    total = len(liquid_contours)
    accepted = 0
    rejected_few_points = 0
    rejected_small_area = 0
    rejected_geometry = 0
    rejected_center_distance = 0
    print(f"Found {total} potential contours inside the brim.")
    for contour in liquid_contours:
        area = cv2.contourArea(contour)
        # Visualize and count rejections
        if len(contour) < 5:
            rejected_few_points += 1
            # Skip drawing contours with fewer than 5 points
            continue
        if area <= 20:
            rejected_small_area += 1
            # Draw rejected contour in yellow (too small area)
            cv2.drawContours(output_image, [contour], -1, (0, 255, 255), 1)
            continue

        # Fit ellipse and apply geometric constraints
        lc, laxes, langle = cv2.fitEllipse(contour)
        lc = np.array(lc)

        center_delta = np.linalg.norm(lc - brim_center)
        angle_delta = abs(langle - brim_angle)
        if angle_delta > 90:
            angle_delta = 180 - angle_delta

        rejection_reason = None
        if center_delta > tol_center:
            rejected_center_distance += 1
            rejection_reason = "rejected_center_distance"
        elif laxes[0] > brim_axes[0] or laxes[1] > brim_axes[1]:
            rejected_geometry += 1
            rejection_reason = "rejected_size"
        elif angle_delta > tol_angle:
            rejected_geometry += 1
            rejection_reason = "rejected_angle"
        if rejection_reason is not None:
            cv2.drawContours(output_image, [contour], -1, (0, 255, 255), 1)
            fitted_candidates.append((lc, laxes, langle, rejection_reason))
            continue

        # Draw accepted in red
        cv2.ellipse(output_image, (tuple(lc), tuple(laxes), langle), (0, 0, 255), 2)
        accepted += 1
        fitted_candidates.append((lc, laxes, langle, "accepted"))

        # Rank candidate
        score = (
            (center_delta / max(tol_center, 1e-6)) ** 2
            + (angle_delta / max(tol_angle, 1e-6)) ** 2
            + (laxes[0] / brim_axes[0]) ** 2
            + (laxes[1] / brim_axes[1]) ** 2
        )
        if score < best_score:
            best_score = score
            best = (lc, laxes, langle)

    print(
        f"Accepted {accepted}/{total} contours as liquid ellipses "
        f"(rejected: few_points={rejected_few_points}, small_area={rejected_small_area}, "
        f"center_distance={rejected_center_distance}, geometry={rejected_geometry})."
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
fig, axes = plt.subplots(2, 3, figsize=(24, 12))  # 2 rows x 3 columns layout
ax = axes.ravel()

ax[0].imshow(image_rgb)
ax[0].set_title("Original Image", fontsize=10)

ax[1].imshow(edges, cmap="gray")
ax[1].set_title("Canny Edges", fontsize=10)

ax[2].imshow(masked_edges, cmap="gray")
ax[2].set_title("Edges Inside Brim Area", fontsize=10)

ax[3].imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
ax[3].set_title(
    "Brim (Blue), Liquid Ellipses (Red), Best (Green), Rejected Contours (Yellow)",
    fontsize=9,
)
ax[4].imshow(cv2.cvtColor(ellipses_image, cv2.COLOR_BGR2RGB))
ax[4].set_title(
    "All Fitted Liquid Ellipses (Best=Green, Accepted=Red, Rejected=Yellow)", fontsize=9
)
ax[5].imshow(cv2.cvtColor(contour_centers_image, cv2.COLOR_BGR2RGB))
ax[5].set_title("Liquid Contours Centers & Distance (px)", fontsize=10)

for a in ax:
    a.set_axis_off()

plt.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.2)
plt.show()
