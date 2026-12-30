import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image
image = cv2.imread("input.jpg.jpg", cv2.IMREAD_GRAYSCALE)

if image is None:
    print("Error: input.jpg.jp not found!")
    exit()

# Add Gaussian noise
mean = 0
sigma = 25

gaussian_noise = np.random.normal(mean, sigma, image.shape)
noisy_image = image + gaussian_noise

# Keep pixel values between 0 and 255
noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

# Apply DFT
dft = np.fft.fft2(noisy_image)
dft_shift = np.fft.fftshift(dft)

# Create Low-Pass Filter
rows, cols = noisy_image.shape
crow, ccol = rows // 2, cols // 2

radius = 30

mask = np.zeros((rows, cols), np.uint8)
cv2.circle(mask, (ccol, crow), radius, 1, -1)

# Apply filter in frequency domain
filtered_dft = dft_shift * mask

# Inverse DFT
filtered_dft = np.fft.ifftshift(filtered_dft)
filtered_image = np.fft.ifft2(filtered_dft)

filtered_image = np.abs(filtered_image)
filtered_image = np.clip(filtered_image, 0, 255).astype(np.uint8)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(noisy_image, cmap="gray")
plt.title("Gaussian Noise Image")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(np.log(1 + np.abs(dft_shift)), cmap="gray")
plt.title("DFT Spectrum")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(filtered_image, cmap="gray")
plt.title("Low-Pass Filtered Image")
plt.axis("off")

plt.tight_layout()
plt.show()