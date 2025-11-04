import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, ReLU, Add,Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint  # <-- ADD THESE
import matplotlib.pyplot as plt

# --- --- --- Copied from denoise.py --- --- ---
def add_rician_noise(image, sigma):
    """
    Adds Rician noise to a given image.
    
    Args:
        image (np.array): The clean input image (normalized 0-1).
        sigma (float): The standard deviation of the Gaussian noise components.
    
    Returns:
        np.array: The noisy image (normalized 0-1).
    """
    if image.max() > 1.0:
        image = image / 255.0
        
    N1 = np.random.normal(0.0, sigma, image.shape)
    N2 = np.random.normal(0.0, sigma, image.shape)
    
    noisy_real = image + N1
    noisy_imag = N2
    
    noisy_image = np.sqrt(noisy_real**2 + noisy_imag**2)
    
    noisy_image = (noisy_image - noisy_image.min()) / (noisy_image.max() - noisy_image.min())
    
    return noisy_image
# --- --- --- End of copied code --- --- ---


# --- --- --- Step 5: Data Preparation --- --- ---
IMG_WIDTH = 256
IMG_HEIGHT = 256
BATCH_SIZE = 4 # You can make this 8 or 16 if you have a good GPU

def data_generator(image_dir, batch_size):
    """
    Yields (noisy_image_batch, clean_image_batch) pairs.
    """
    # Get all image file paths
    # The '**' searches all subdirectories
    image_paths = glob.glob(os.path.join(image_dir, '**', '*.jpg'), recursive=True)
    
    print(f"Found {len(image_paths)} images in {image_dir}")
    
    while True: # Loop forever so the generator never stops
        # Select random batch_size image paths
        batch_paths = np.random.choice(image_paths, size=batch_size)
        
        # Initialize empty arrays for the batch
        batch_clean = np.zeros((batch_size, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
        batch_noisy = np.zeros((batch_size, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
        
        for i, img_path in enumerate(batch_paths):
            # Load and process the clean image
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
            img_clean_float = img.astype(np.float32) / 255.0
            
            # Add noise
            # We vary the noise level slightly for each image
            # This makes the model more robust (as suggested by ref [1])
            noise_sigma = np.random.uniform(0.05, 0.15) 
            img_noisy_float = add_rician_noise(img_clean_float, noise_sigma)
            
            # Add to the batch (expanding dims for grayscale channel)
            batch_clean[i] = np.expand_dims(img_clean_float, axis=-1)
            batch_noisy[i] = np.expand_dims(img_noisy_float, axis=-1)
            
        yield batch_noisy, batch_clean

# --- --- --- Test the Data Generator --- --- ---
# This part checks if our generator is working before we build the model
print("Testing the data generator...")

# !!! UPDATE THIS PATH !!!
# Make sure this points to your 'training' folder
TRAIN_DIR = 'Training' 

# Create the generator
train_gen = data_generator(TRAIN_DIR, BATCH_SIZE)

# Get one batch of data
noisy_batch, clean_batch = next(train_gen)

print(f"Batch shapes: Noisy={noisy_batch.shape}, Clean={clean_batch.shape}")

# Display the first image from the batch to check
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Sample Clean Image (from batch)")
plt.imshow(clean_batch[0, :, :, 0], cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Sample Noisy Image (from batch)")
plt.imshow(noisy_batch[0, :, :, 0], cmap='gray')
plt.axis('off')

plt.show()

# --- --- --- Step 5 (Part 2): Build the Model --- --- ---

def build_model(height, width, channels=1):
    """
    Builds a residual CNN with Dropout for regularization.
    """
    inputs = Input(shape=(height, width, channels))
    
    conv1 = Conv2D(64, (3, 3), padding='same')(inputs)
    conv1 = ReLU()(conv1)
    
    conv2 = Conv2D(64, (3, 3), padding='same')(conv1)
    conv2 = ReLU()(conv2)
    conv2 = Dropout(0.2)(conv2)  # <-- ADDED DROPOUT
    
    conv3 = Conv2D(64, (3, 3), padding='same')(conv2)
    conv3 = ReLU()(conv3)
    conv3 = Dropout(0.2)(conv3)  # <-- ADDED DROPOUT
    
    residual = Add()([inputs, conv3])
    
    output = Conv2D(channels, (3, 3), padding='same')(residual)
    
    model = Model(inputs=inputs, outputs=output)
    
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='mean_squared_error')
    
    return model

# --- --- --- Step 5 (Part 3): Train the Model --- --- ---

# --- --- --- Step 5 (Part 3): Train the Model --- --- ---

print("\nBuilding the model...")
model = build_model(IMG_HEIGHT, IMG_WIDTH)
model.summary()

# !!! UPDATE THESE PATHS if needed !!!
TRAIN_DIR = 'training'
TEST_DIR = 'testing'

# 1. Count the total number of images for our step calculations
num_train_images = len(glob.glob(os.path.join(TRAIN_DIR, '**', '*.jpg'), recursive=True))
num_test_images = len(glob.glob(os.path.join(TEST_DIR, '**', '*.jpg'), recursive=True))

print(f"Found {num_train_images} training images and {num_test_images} testing images.")

# 2. Calculate steps per epoch
STEPS_PER_EPOCH = num_train_images // BATCH_SIZE
VALIDATION_STEPS = num_test_images // 2  # Use batch_size=2 for validation

if STEPS_PER_EPOCH == 0 or VALIDATION_STEPS == 0:
    print("\n--- ERROR ---")
    print("Could not find images. Make sure TRAIN_DIR and TEST_DIR are correct.")
    print("Your folders must contain .jpg images, including in subfolders.")
else:
    # 3. Create generators
    train_generator = data_generator(TRAIN_DIR, BATCH_SIZE)
    test_generator = data_generator(TEST_DIR, batch_size=2) 

    # 4. Define Callbacks
    
    # This stops training when 'val_loss' stops improving for 5 epochs
    early_stopper = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        verbose=1,
        mode='min'
    )
    
    # This saves only the best model
    model_checkpoint = ModelCheckpoint(
        'mri_denoise_model_BEST.h5',  # <-- Save to a new file
        monitor='val_loss', 
        save_best_only=True,
        verbose=1,
        mode='min'
    )
    
    # We will train for a max of 50 epochs, but EarlyStopping will find the best time to quit
    EPOCHS = 50 

    print("\nStarting model training with EarlyStopping...")
    
    # 5. Fit the model
    history = model.fit(
        train_generator,
        steps_per_epoch=STEPS_PER_EPOCH,
        epochs=EPOCHS,
        validation_data=test_generator,
        validation_steps=VALIDATION_STEPS,
        callbacks=[early_stopper, model_checkpoint]  # <-- Pass in our new callbacks
    )

    # --- --- --- Step 5 (Part 4): Check Results --- --- ---
    print("\nTraining complete.")
    print("The best model was saved as 'mri_denoise_model_BEST.h5'")

    # Plot the training loss
    print("Plotting training and validation loss...")
    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.legend()
    plt.show()

    print("\nModel training script finished!")

print("Data generator test complete. If you see two images, it's working.")