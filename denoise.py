import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_nl_means
from tensorflow.keras.models import load_model  # <-- For loading our DL model
import tensorflow as tf

# Suppress TensorFlow GPU logging
tf.get_logger().setLevel('ERROR')

def add_rician_noise(image, sigma):
    """Adds Rician noise to a given image (normalized 0-1)."""
    if image.max() > 1.0:
        image = image / 255.0
    N1 = np.random.normal(0.0, sigma, image.shape)
    N2 = np.random.normal(0.0, sigma, image.shape)
    noisy_real = image + N1
    noisy_imag = N2
    noisy_image = np.sqrt(noisy_real**2 + noisy_imag**2)
    noisy_image = (noisy_image - noisy_image.min()) / (noisy_image.max() - noisy_image.min())
    return noisy_image

# --- --- --- Main script --- --- ---

# 1. Load the clean image
image_path = 'image (10).jpg' 
clean_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if clean_image is None:
    print(f"Error: Could not load image from {image_path}")
else:
    # 2. Normalize and create noisy version
    clean_image = cv2.normalize(clean_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    clean_image_float = clean_image.astype(np.float32) / 255.0
    noise_sigma = 0.1 
    noisy_image = add_rician_noise(clean_image_float, noise_sigma)
    noisy_image_uint8 = (noisy_image * 255).astype(np.uint8)

    # 3. Calculate metrics for Noisy Image
    psnr_noisy = peak_signal_noise_ratio(clean_image, noisy_image_uint8)
    ssim_noisy = structural_similarity(clean_image, noisy_image_uint8, data_range=255)
    print(f"--- Metrics for Noisy Image ---")
    print(f"PSNR: {psnr_noisy:.2f} dB, SSIM: {ssim_noisy:.4f}")

    # 4. Apply Non-Local Means Denoising
    print("Applying Non-Local Means filter... (this may take a moment)")
    nl_means_denoised = denoise_nl_means(noisy_image, h=noise_sigma, patch_size=7, patch_distance=11)
    nl_means_denoised_uint8 = (nl_means_denoised * 255).astype(np.uint8)

    # 5. Calculate metrics for NLM
    psnr_nl_means = peak_signal_noise_ratio(clean_image, nl_means_denoised_uint8)
    ssim_nl_means = structural_similarity(clean_image, nl_means_denoised_uint8, data_range=255)
    print(f"--- Metrics for NL-Means Denoised Image ---")
    print(f"PSNR: {psnr_nl_means:.2f} dB, SSIM: {ssim_nl_means:.4f}")

    # --- --- --- NEW CODE FROM STEP 6 --- --- ---

    # 6. Apply Deep Learning Model
    print("Loading deep learning model 'mri_denoise_model.h5'...")
    model = load_model('mri_denoise_model_BEST.h5')
    
    # 7. Prepare the image for the model
    # Model expects shape: (batch_size, height, width, channels)
    # Our model was trained on 256x256 images
    IMG_HEIGHT = 256
    IMG_WIDTH = 256
    
    # Resize our noisy image to 256x256
    noisy_image_resized = cv2.resize(noisy_image, (IMG_WIDTH, IMG_HEIGHT))
    
    # Add the batch and channel dimensions
    model_input = np.expand_dims(noisy_image_resized, axis=0) # Shape: (1, 256, 256)
    model_input = np.expand_dims(model_input, axis=-1)       # Shape: (1, 256, 256, 1)

    print("Applying Deep Learning model...")
    # 8. Predict (denoise) the image
    dl_denoised = model.predict(model_input)
    
    # 9. Post-process the output
    # Remove batch and channel dimensions
    dl_denoised = np.squeeze(dl_denoised) # Shape: (256, 256)
    # Clip values to 0-1 range and convert to 0-255 uint8
    dl_denoised = np.clip(dl_denoised, 0.0, 1.0)
    dl_denoised_uint8 = (dl_denoised * 255).astype(np.uint8)
    
    # 10. Calculate metrics for DL model
    # We must compare against a resized clean image for a fair comparison
    clean_image_resized = cv2.resize(clean_image, (IMG_WIDTH, IMG_HEIGHT))
    
    psnr_dl = peak_signal_noise_ratio(clean_image_resized, dl_denoised_uint8)
    ssim_dl = structural_similarity(clean_image_resized, dl_denoised_uint8, data_range=255)
    print(f"--- Metrics for Deep Learning Denoised Image ---")
    print(f"PSNR: {psnr_dl:.2f} dB, SSIM: {ssim_dl:.4f}")
    
    # --- --- --- END OF NEW CODE --- --- ---

    # 11. Display ALL results (Updated to 4 panels)
    plt.figure(figsize=(20, 10))
    
    plt.subplot(2, 2, 1)
    plt.title('Original Clean Image')
    plt.imshow(clean_image, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.title(f'Noisy\n(PSNR: {psnr_noisy:.2f} dB, SSIM: {ssim_noisy:.4f})')
    plt.imshow(noisy_image, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2, 2, 3)
    plt.title(f'NL-Means Denoised\n(PSNR: {psnr_nl_means:.2f} dB, SSIM: {ssim_nl_means:.4f})')
    plt.imshow(nl_means_denoised, cmap='gray')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.title(f'Deep Learning Denoised\n(PSNR: {psnr_dl:.2f} dB, SSIM: {ssim_dl:.4f})')
    plt.imshow(dl_denoised, cmap='gray') # Show the 256x256 resized output
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

    print("Project complete! You have successfully compared all methods.")