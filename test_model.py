"""
Fake Currency Detection - Model Testing Script
Run this script to test the trained model on test images
"""

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import numpy as np

print("=" * 60)
print("Fake Currency Detection - Model Testing")
print("=" * 60)

# Check if model exists
model_path = 'Fake-currency.keras'
if not os.path.exists(model_path):
    print(f"[ERROR] Model file not found at {model_path}")
    print("Please train the model first by running: python train_model.py")
    exit(1)

# Load the model
print(f"\n[INFO] Loading model from {model_path}...")
model = load_model(model_path)
print("[OK] Model loaded successfully!")

# Test dataset path
test_path = 'Indian Currency Dataset/test'

if not os.path.exists(test_path):
    print(f"[ERROR] Test folder not found at {test_path}")
    exit(1)

# Create test data generator
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

print(f"\n[INFO] Test Dataset Info:")
print(f"   Total images: {test_generator.samples}")
print(f"   Classes: {test_generator.class_indices}")

# Evaluate on test set
print("\n[TEST] Testing model on test set...")
print("-" * 60)

test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)

print("-" * 60)
print(f"\n[RESULTS] Test Results:")
print(f"   Loss: {test_loss:.4f}")
print(f"   Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Get predictions for detailed analysis
print("\n[INFO] Getting detailed predictions...")
predictions = model.predict(test_generator, verbose=1)
predicted_classes = (predictions > 0.5).astype(int).flatten()

# Get true labels
true_labels = test_generator.classes

# Calculate per-class accuracy
class_names = list(test_generator.class_indices.keys())
class_indices = test_generator.class_indices

print(f"\n[ANALYSIS] Per-Class Analysis:")
for class_name, class_idx in class_indices.items():
    mask = true_labels == class_idx
    if np.sum(mask) > 0:
        class_accuracy = np.mean(predicted_classes[mask] == class_idx)
        print(f"   {class_name.capitalize()}: {class_accuracy*100:.2f}% ({np.sum(mask)} images)")

# Show some example predictions
print("\n[SAMPLES] Sample Predictions:")
print("-" * 60)

# Get file paths
filenames = test_generator.filenames

# Show first 10 predictions
for i in range(min(10, len(filenames))):
    filename = filenames[i]
    true_label = class_names[true_labels[i]]
    pred_value = predictions[i][0]
    pred_label = class_names[1] if pred_value > 0.5 else class_names[0]
    confidence = pred_value * 100 if pred_value > 0.5 else (1 - pred_value) * 100
    status = "[OK]" if pred_label == true_label else "[X]"
    
    print(f"{status} {filename[:50]:<50} | True: {true_label:4s} | Pred: {pred_label:4s} | Conf: {confidence:.1f}%")

print("\n" + "=" * 60)
print("[SUCCESS] Testing completed!")
print("=" * 60)

