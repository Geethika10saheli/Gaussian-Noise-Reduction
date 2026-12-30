import streamlit as st
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Gaussian Noise Reduction",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Gaussian Noise Reduction Using Low-Pass Frequency Filtering")
st.write(
    "An Image Processing application using DFT and Gaussian Low-Pass Filtering "
    "to reduce Gaussian noise."
)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Parameters")

sigma = st.sidebar.slider(
    "Gaussian Noise Level (σ)",
    min_value=5,
    max_value=75,
    value=25,
    step=5
)

cutoff = st.sidebar.slider(
    "Gaussian Filter Cutoff (D₀)",
    min_value=5,
    max_value=100,
    value=30,
    step=5
)

# ---------------- IMAGE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📂 Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read uploaded image
    pil_image = Image.open(uploaded_file).convert("L")
    original = np.array(pil_image)

    # ---------------- GAUSSIAN NOISE ----------------
    np.random.seed(42)

    noise = np.random.normal(
        0,
        sigma,
        original.shape
    )

    noisy = original.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    # ---------------- DFT ----------------
    dft = np.fft.fft2(noisy)
    dft_shift = np.fft.fftshift(dft)

    # ---------------- GAUSSIAN LOW PASS FILTER ----------------
    rows, cols = noisy.shape

    crow = rows // 2
    ccol = cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (x - ccol) ** 2 +
        (y - crow) ** 2
    )

    gaussian_filter = np.exp(
        -(distance ** 2) / (2 * cutoff ** 2)
    )

    # ---------------- APPLY FILTER ----------------
    filtered_dft = dft_shift * gaussian_filter

    # ---------------- INVERSE DFT ----------------
    filtered_dft = np.fft.ifftshift(filtered_dft)

    filtered = np.fft.ifft2(filtered_dft)

    filtered = np.abs(filtered)

    filtered = np.clip(
        filtered,
        0,
        255
    ).astype(np.uint8)

    # ---------------- METRICS ----------------
    mse_noisy = mean_squared_error(original, noisy)
    mse_filtered = mean_squared_error(original, filtered)

    psnr_noisy = peak_signal_noise_ratio(
        original,
        noisy,
        data_range=255
    )

    psnr_filtered = peak_signal_noise_ratio(
        original,
        filtered,
        data_range=255
    )

    ssim_noisy = structural_similarity(
        original,
        noisy,
        data_range=255
    )

    ssim_filtered = structural_similarity(
        original,
        filtered,
        data_range=255
    )

    # ---------------- DISPLAY IMAGES ----------------
    st.subheader("📊 Image Processing Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(
            original,
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.image(
            noisy,
            caption="Gaussian Noise Image",
            use_container_width=True
        )

    with col3:
        st.image(
            filtered,
            caption="Denoised Image",
            use_container_width=True
        )

    # ---------------- DFT SPECTRUM ----------------
    st.subheader("🔬 Frequency Domain Analysis")

    spectrum = np.log(
        1 + np.abs(dft_shift)
    )

    spectrum = cv2.normalize(
        spectrum,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            spectrum,
            caption="DFT Spectrum",
            use_container_width=True
        )

    with col2:
        filter_display = (gaussian_filter * 255).astype(np.uint8)

        st.image(
            filter_display,
            caption="Gaussian Low-Pass Filter",
            use_container_width=True
        )

    # ---------------- PERFORMANCE ----------------
    st.subheader("📈 Performance Comparison")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "MSE",
            f"{mse_filtered:.2f}",
            f"{mse_noisy - mse_filtered:.2f}"
        )

    with col2:
        st.metric(
            "PSNR (dB)",
            f"{psnr_filtered:.2f}",
            f"{psnr_filtered - psnr_noisy:.2f}"
        )

    with col3:
        st.metric(
            "SSIM",
            f"{ssim_filtered:.4f}",
            f"{ssim_filtered - ssim_noisy:.4f}"
        )

    # ---------------- DOWNLOAD ----------------
    success, encoded_image = cv2.imencode(
        ".png",
        filtered
    )

    if success:
        st.download_button(
            label="⬇️ Download Denoised Image",
            data=encoded_image.tobytes(),
            file_name="denoised_image.png",
            mime="image/png"
        )

else:

    st.info(
        "👆 Please upload an image to start the noise reduction process."
    )

st.divider()

st.caption(
    "Digital Image Processing Project | DFT + Gaussian Low-Pass Filtering"
)
