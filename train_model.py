"""
Fake Currency Detection - Model Training Script
Run this script to train the model from scratch
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.models import Model
import os

print("=" * 60)
print("Fake Currency Detection - Model Training")
print("=" * 60)

# Dataset paths
folder_path = 'Indian Currency Dataset'
train_path = os.path.join(folder_path, 'train')
validation_path = os.path.join(folder_path, 'validation')
test_path = os.path.join(folder_path, 'test')

# Check if paths exist
if not os.path.exists(train_path):
    print(f"[ERROR] Training folder not found at {train_path}")
    exit(1)

print(f"\n[OK] Dataset found at: {folder_path}")

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# No augmentation for validation and test
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Batch size and image size
batch_size = 32
target_size = (224, 224)

print("\n[INFO] Creating data generators...")

# Create data generators
train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True,
    seed=42
)

validation_generator = val_test_datagen.flow_from_directory(
    validation_path,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False,
    seed=42
)

test_generator = val_test_datagen.flow_from_directory(
    test_path,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False,
    seed=42
)

print(f"[OK] Training images: {train_generator.samples}")
print(f"[OK] Validation images: {validation_generator.samples}")
print(f"[OK] Test images: {test_generator.samples}")
print(f"[OK] Class mapping: {train_generator.class_indices}")

# Build the model
print("\n[INFO] Building model...")

# Load MobileNetV2 as base model (pre-trained on ImageNet)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model layers
base_model.trainable = False

# Add custom classification head
x = base_model.output
x = Flatten()(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

# Create the full model
model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("[OK] Model built successfully!")
print(f"\nModel Summary:")
model.summary()

# Train the model
print("\n[TRAINING] Starting training...")
print("-" * 60)

num_epochs = 5
history = model.fit(
    train_generator,
    epochs=num_epochs,
    validation_data=validation_generator,
    verbose=1
)

print("-" * 60)
print("\n[SUCCESS] Training completed!")

# Evaluate on test set
print("\n[EVALUATION] Evaluating on test set...")
test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Save the model
model_path = 'Fake-currency.keras'
print(f"\n[SAVING] Saving model to {model_path}...")
model.save(model_path)
print("[OK] Model saved successfully!")

# Print final summary
print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)
print(f"Training Samples: {train_generator.samples}")
print(f"Validation Samples: {validation_generator.samples}")
print(f"Test Samples: {test_generator.samples}")
print(f"Epochs: {num_epochs}")
print(f"Final Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Model saved as: {model_path}")
print("=" * 60)
print("\n[SUCCESS] All done! You can now use the model in Deploy.py")

