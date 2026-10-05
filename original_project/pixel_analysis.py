
from PIL import Image
import numpy as np
import cv2

# ============================================================
# PIXEL-BASED PLANT DISEASE ANALYSIS
# Leaf segmentation + abnormal pixel detection
# ============================================================

IMAGE_PATH = "test_leaf.jpg"

# ------------------------------------------------------------
# 1. Read image
# ------------------------------------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")
rgb = np.array(image)

height, width = rgb.shape[:2]

# OpenCV uses BGR
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

# ------------------------------------------------------------
# 2. Convert RGB image to HSV
# ------------------------------------------------------------

hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

H = hsv[:, :, 0]
S = hsv[:, :, 1]
V = hsv[:, :, 2]

# ------------------------------------------------------------
# 3. Create leaf mask
# ------------------------------------------------------------

# Green/yellow/orange vegetation colours
leaf_mask = (
    (S > 35) &
    (V > 40) &
    (
        ((H >= 20) & (H <= 95))
    )
)

leaf_mask = leaf_mask.astype(np.uint8) * 255

# Clean small holes/noise
kernel = np.ones((7, 7), np.uint8)

leaf_mask = cv2.morphologyEx(
    leaf_mask,
    cv2.MORPH_CLOSE,
    kernel
)

leaf_mask = cv2.morphologyEx(
    leaf_mask,
    cv2.MORPH_OPEN,
    kernel
)

# ------------------------------------------------------------
# 4. Keep largest connected region
# ------------------------------------------------------------

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    leaf_mask,
    connectivity=8
)

if num_labels > 1:

    largest_label = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    leaf_mask = np.where(
        labels == largest_label,
        255,
        0
    ).astype(np.uint8)

# ------------------------------------------------------------
# 5. Detect abnormal pixels INSIDE leaf only
# ------------------------------------------------------------

# Brown / dark lesion pixels
brown_or_dark = (
    (H < 25) &
    (S > 70) &
    (V < 180)
)

# Orange/yellow abnormal regions
orange_yellow = (
    (H >= 10) &
    (H < 35) &
    (S > 90) &
    (V > 70)
)

# Very dark lesion regions
dark_lesion = (
    (V < 100) &
    (S > 50)
)

abnormal_pixels = (
    brown_or_dark |
    orange_yellow |
    dark_lesion
)

# IMPORTANT:
# Only count abnormal pixels that are inside the leaf.
abnormal_pixels = (
    abnormal_pixels &
    (leaf_mask > 0)
)

# ------------------------------------------------------------
# 6. Calculate percentages
# ------------------------------------------------------------

leaf_pixel_count = np.sum(leaf_mask > 0)

abnormal_pixel_count = np.sum(abnormal_pixels)

if leaf_pixel_count > 0:
    affected_percentage = (
        abnormal_pixel_count /
        leaf_pixel_count
    ) * 100
else:
    affected_percentage = 0

# ------------------------------------------------------------
# 7. Create leaf mask visualization
# ------------------------------------------------------------

leaf_visual = np.zeros_like(rgb)

leaf_visual[leaf_mask > 0] = rgb[leaf_mask > 0]

Image.fromarray(leaf_visual).save(
    "leaf_mask.png"
)

# ------------------------------------------------------------
# 8. Highlight abnormal pixels
# ------------------------------------------------------------

result = rgb.copy()

# Red highlight ONLY abnormal pixels
result[abnormal_pixels] = [255, 0, 0]

Image.fromarray(result).save(
    "pixel_analysis_result.png"
)

# ------------------------------------------------------------
# 9. Create abnormal-pixel mask
# ------------------------------------------------------------

abnormal_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

abnormal_mask[abnormal_pixels] = 255

Image.fromarray(abnormal_mask).save(
    "abnormal_pixel_mask.png"
)

# ------------------------------------------------------------
# 10. Decision
# ------------------------------------------------------------

if affected_percentage >= 10:
    result_text = "POTENTIALLY DISEASED"
else:
    result_text = "LOW ABNORMAL PIXEL AREA"

# ------------------------------------------------------------
# 11. Print results
# ------------------------------------------------------------

print("=" * 60)
print("PIXEL-BASED PLANT DISEASE ANALYSIS")
print("=" * 60)

print(f"Image size              : {width} x {height}")
print(f"Total image pixels      : {width * height:,}")

print(f"Leaf pixels             : {leaf_pixel_count:,}")
print(f"Abnormal pixels         : {abnormal_pixel_count:,}")

print()
print(
    f"Leaf area affected      : "
    f"{affected_percentage:.2f}%"
)

print()
print(f"RESULT                  : {result_text}")

print()
print("Generated files:")
print("  leaf_mask.png")
print("  abnormal_pixel_mask.png")
print("  pixel_analysis_result.png")

print("=" * 60)
