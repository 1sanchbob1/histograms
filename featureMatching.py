import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("water_drop.jpg", cv2.IMREAD_GRAYSCALE)

equalized = cv2.equalizeHist(img)


plt.figure(figsize=(10,4))


plt.subplot(1, 2, 1)
plt.hist(img.ravel(), bins=256)
plt.title("Original Image Histogram")
plt.xlabel("Pixel Value")
plt.ylabel("Frequency")

plt.subplot(1, 2, 2)
plt.hist(equalized.ravel(), bins=256)
plt.title("Equalized Image Histogram")
plt.xlabel("Pixel Value")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()
