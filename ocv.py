import cv2
import matplotlib.pyplot as plt
import numpy as np

# Load the image and create copies
image_path = "cup/test2.jpg"  # <-- Make sure this path is correct
image_bgr = cv2.imread(image_path)
if image_bgr is None:
    raise FileNotFoundError(f"Image not found at '{image_path}'")

output_image = image_bgr.copy()
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# 1. Pre-process Image
image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
image_blur = cv2.GaussianBlur(image_gray, (7, 7), 0)  # Slightly more blur can help

# 2. Find Edges
# We might need different thresholds for the brim vs. the liquid
edges = cv2.Canny(image_blur, 50, 100)  # Lower high-threshold to catch weaker edges

# --- STAGE 1: Find the Cup Brim ---
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Find the largest contour by area to ensure we get the brim
if not contours:
    raise ValueError("No contours found in the image. Adjust Canny thresholds.")
largest_contour = max(contours, key=cv2.contourArea)

# Fit an ellipse to the largest contour (the brim)
if len(largest_contour) >= 5:
    brim_ellipse = cv2.fitEllipse(largest_contour)
else:
    raise ValueError("Largest contour has fewer than 5 points. Cannot fit ellipse.")

# --- STAGE 2: Find the Liquid Surface Inside the Brim ---

# 3. Create a mask from the brim ellipse
# We shrink the mask slightly to avoid the brim edge itself
brim_mask = np.zeros(image_gray.shape, dtype=np.uint8)
# Get ellipse parameters for scaling
center, axes, angle = brim_ellipse
# Shrink the axes by a few pixels (e.g., 5 pixels)
shrunk_axes = (max(0, axes[0] - 10), max(0, axes[1] - 10))
shrunk_ellipse = (center, shrunk_axes, angle)
cv2.ellipse(brim_mask, shrunk_ellipse, 255, -1)  # Draw filled, slightly smaller ellipse

# 4. Isolate the edges that are ONLY inside the brim mask
masked_edges = cv2.bitwise_and(edges, edges, mask=brim_mask)

# 5. Find contours on the masked edges
liquid_contours, _ = cv2.findContours(
    masked_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
)

liquid_ellipse = None
if liquid_contours:
    # Find the largest contour within the mask
    largest_liquid_contour = max(liquid_contours, key=cv2.contourArea)

    # Fit an ellipse to the liquid contour if it's large enough
    if (
        len(largest_liquid_contour) >= 5
        and cv2.contourArea(largest_liquid_contour) > 50
    ):
        liquid_ellipse = cv2.fitEllipse(largest_liquid_contour)

# --- Visualization ---

# Draw the ellipses on the output image
# Draw brim in blue
cv2.ellipse(output_image, brim_ellipse, (255, 0, 0), 2)  # Blue in BGR

# Draw liquid surface in red
if liquid_ellipse:
    cv2.ellipse(output_image, liquid_ellipse, (0, 0, 255), 2)  # Red in BGR

# Display the results
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
ax = axes.ravel()

ax[0].imshow(image_rgb)
ax[0].set_title("Original Image")

ax[1].imshow(masked_edges, cmap="gray")
ax[1].set_title("Edges Inside Brim Area")

ax[2].imshow(cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB))
ax[2].set_title("Brim (Blue) & Liquid (Red)")

for a in ax:
    a.set_axis_off()

plt.tight_layout()
plt.show()
