import matplotlib.pyplot as plt
from skimage import color, img_as_ubyte, io  # <-- 1. Import io
from skimage.draw import ellipse_perimeter
from skimage.feature import canny
from skimage.transform import hough_ellipse

# Load picture, convert to grayscale and detect edges
# image_rgb = data.coffee()[0:220, 160:420] # <-- This is the old line
image_rgb = io.imread("cup/im2.jpg")  # <-- 2. Load your local image here

# --- Important Note ---
# The rest of the parameters are tuned for the coffee cup.
# You will likely need to adjust them for your image.
# For example: sigma, thresholds, accuracy, min_size, max_size.

image_gray = color.rgb2gray(image_rgb)
edges = canny(image_gray, sigma=0.8, low_threshold=0.2, high_threshold=0.7)

# Perform a Hough Transform
result = hough_ellipse(edges, accuracy=20, threshold=250, min_size=100, max_size=120)
result.sort(order="accumulator")


# Check if any ellipses were found
if len(result) > 0:
    # Estimated parameters for the best ellipse
    best = list(result[-1])
    yc, xc, a, b = (int(round(x)) for x in best[1:5])
    orientation = best[5]

    # Draw the ellipse on the original image
    cy, cx = ellipse_perimeter(yc, xc, a, b, orientation)

    # Ensure drawn pixels are within image bounds
    cy[cy >= image_rgb.shape[0]] = image_rgb.shape[0] - 1
    cx[cx >= image_rgb.shape[1]] = image_rgb.shape[1] - 1
    cy[cy < 0] = 0
    cx[cx < 0] = 0

    image_rgb[cy, cx] = (0, 0, 255)  # Blue ellipse on original

    # Draw the edge (white) and the resulting ellipse (red)
    edges = color.gray2rgb(img_as_ubyte(edges))
    edges[cy, cx] = (250, 0, 0)  # Red ellipse on edges
else:
    print("No ellipses found! Try adjusting the parameters.")
    edges = color.gray2rgb(img_as_ubyte(edges))


fig2, (ax1, ax2) = plt.subplots(
    ncols=2, nrows=1, figsize=(8, 4), sharex=True, sharey=True
)

ax1.set_title("Original picture")
ax1.imshow(image_rgb)

ax2.set_title("Edge (white) and result (red)")
ax2.imshow(edges)

plt.show()
