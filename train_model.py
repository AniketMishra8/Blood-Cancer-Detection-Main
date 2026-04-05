"""
============================================================================
 Blood Cancer (Leukemia) Early Detection — Model Training Script
============================================================================
 Project: Early Blood Cancer Detection using Deep Learning
 Model:   ResNet50 with Transfer Learning
 Dataset: C-NMC Leukemia Classification Dataset
 
 Classes:
   - ALL (Acute Lymphoblastic Leukemia) = 1 (Cancerous)
   - HEM (Hematogones / Normal)         = 0 (Healthy)

 USAGE:
   python train_model.py

 NOTE: This script is optimized for CPU training. For GPU/Colab training,
       set USE_GPU_OPTIMIZATIONS = True below.
============================================================================
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import cv2
import glob as gb
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Input
)
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================================
# CONFIGURATION
# ============================================================================
IMG_SIZE = 128                    # Image resize dimension
BATCH_SIZE = 16                   # Batch size (16 for CPU, increase for GPU)
EPOCHS = 15                       # Training epochs
LEARNING_RATE = 0.0001            # Initial learning rate
VALIDATION_SPLIT = 0.2            # Train/validation split ratio
USE_GPU_OPTIMIZATIONS = False     # Set True if running on GPU/Colab
FREEZE_BASE = True                # Freeze ResNet50 base layers

# Paths (relative to this script's location)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, '..', 'C-NMC_Leukemia')
TRAIN_DIR = os.path.join(DATASET_DIR, 'training_data')
VALID_DIR = os.path.join(DATASET_DIR, 'validation_data')
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'blood_cancer_model.h5')
HISTORY_PATH = os.path.join(MODEL_DIR, 'training_history.json')
METRICS_PATH = os.path.join(MODEL_DIR, 'model_metrics.json')

# GPU optimizations
if USE_GPU_OPTIMIZATIONS:
    BATCH_SIZE = 32
    EPOCHS = 25

# ============================================================================
# DATA LOADING
# ============================================================================

def load_training_data():
    """Load training images from C-NMC dataset folds."""
    print("\n" + "="*60)
    print("  LOADING TRAINING DATA")
    print("="*60)
    
    all_images = []  # ALL (cancerous) image paths
    hem_images = []  # HEM (normal) image paths
    
    # Iterate through training folds
    for folder in sorted(os.listdir(TRAIN_DIR)):
        fold_path = os.path.join(TRAIN_DIR, folder)
        if not os.path.isdir(fold_path):
            continue
            
        for category in os.listdir(fold_path):
            category_path = os.path.join(fold_path, category)
            if not os.path.isdir(category_path):
                continue
                
            files = gb.glob(os.path.join(category_path, '*.bmp'))
            print(f"  → {folder}/{category}: {len(files)} images")
            
            if category.lower() == 'all':
                all_images.extend(files)
            elif category.lower() == 'hem':
                hem_images.extend(files)
    
    print(f"\n  Total ALL (cancerous) images: {len(all_images)}")
    print(f"  Total HEM (normal) images:   {len(hem_images)}")
    print(f"  Total training images:       {len(all_images) + len(hem_images)}")
    
    # Load and preprocess images
    print("\n  Loading and resizing images...")
    images = []
    labels = []
    
    # Load ALL images (label = 1)
    for i, img_path in enumerate(all_images):
        if (i + 1) % 500 == 0:
            print(f"    ALL images: {i+1}/{len(all_images)}")
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(1)
    
    # Load HEM images (label = 0)
    for i, img_path in enumerate(hem_images):
        if (i + 1) % 500 == 0:
            print(f"    HEM images: {i+1}/{len(hem_images)}")
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(0)
    
    images = np.array(images, dtype=np.float32)
    labels = np.array(labels)
    
    # Normalize pixel values to [0, 1]
    images = images / 255.0
    
    print(f"\n  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Class distribution: ALL={np.sum(labels==1)}, HEM={np.sum(labels==0)}")
    
    return images, labels


def load_validation_data():
    """Load validation data with CSV labels."""
    print("\n" + "="*60)
    print("  LOADING VALIDATION DATA")
    print("="*60)
    
    csv_path = os.path.join(VALID_DIR, 'C-NMC_test_prelim_phase_data_labels.csv')
    img_dir = os.path.join(VALID_DIR, 'C-NMC_test_prelim_phase_data')
    
    if not os.path.exists(csv_path):
        print("  ⚠ Validation CSV not found. Using train/test split instead.")
        return None, None
    
    valid_data = pd.read_csv(csv_path)
    print(f"  Validation samples: {len(valid_data)}")
    
    images = []
    labels = []
    
    for idx, row in valid_data.iterrows():
        if (idx + 1) % 500 == 0:
            print(f"    Processing: {idx+1}/{len(valid_data)}")
        img_path = os.path.join(img_dir, row['new_names'])
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(row['labels'])
    
    images = np.array(images, dtype=np.float32) / 255.0
    labels = np.array(labels)
    
    print(f"  Loaded: {len(images)} validation images")
    
    return images, labels


# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def build_model():
    """Build ResNet50 transfer learning model for binary classification."""
    print("\n" + "="*60)
    print("  BUILDING MODEL: ResNet50 + Transfer Learning")
    print("="*60)
    
    # Load pre-trained ResNet50 (without top classification layers)
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model layers
    if FREEZE_BASE:
        for layer in base_model.layers:
            layer.trainable = False
        print("  ✓ Base model layers frozen (transfer learning)")
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(1, activation='sigmoid')(x)  # Binary classification
    
    model = Model(inputs=base_model.input, outputs=x)
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Model summary
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    print(f"  Total parameters:       {trainable + non_trainable:,}")
    print(f"  Trainable parameters:   {trainable:,}")
    print(f"  Non-trainable params:   {non_trainable:,}")
    
    return model


# ============================================================================
# DATA AUGMENTATION
# ============================================================================

def create_data_augmentor():
    """Create data augmentation pipeline."""
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )


# ============================================================================
# TRAINING
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val):
    """Train the model with callbacks and data augmentation."""
    print("\n" + "="*60)
    print("  TRAINING MODEL")
    print("="*60)
    print(f"  Epochs:      {EPOCHS}")
    print(f"  Batch size:  {BATCH_SIZE}")
    print(f"  Train size:  {len(X_train)}")
    print(f"  Val size:    {len(X_val)}")
    
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Data augmentation
    augmentor = create_data_augmentor()
    
    # Train
    start_time = time.time()
    
    history = model.fit(
        augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    elapsed = time.time() - start_time
    print(f"\n  ✓ Training completed in {elapsed/60:.1f} minutes")
    
    return history


# ============================================================================
# EVALUATION & SAVING
# ============================================================================

def evaluate_model(model, X_val, y_val):
    """Evaluate model and generate metrics."""
    print("\n" + "="*60)
    print("  EVALUATING MODEL")
    print("="*60)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"  Validation Loss:     {loss:.4f}")
    print(f"  Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Predictions
    y_pred_prob = model.predict(X_val, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Classification report
    print("\n  Classification Report:")
    print("-" * 50)
    report = classification_report(
        y_val, y_pred,
        target_names=['HEM (Normal)', 'ALL (Cancer)'],
        output_dict=True
    )
    print(classification_report(
        y_val, y_pred,
        target_names=['HEM (Normal)', 'ALL (Cancer)']
    ))
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]:4d}  FP={cm[0][1]:4d}")
    print(f"    FN={cm[1][0]:4d}  TP={cm[1][1]:4d}")
    
    # Save metrics
    metrics = {
        'validation_loss': float(loss),
        'validation_accuracy': float(accuracy),
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'model_architecture': 'ResNet50 + Transfer Learning',
        'image_size': IMG_SIZE,
        'training_date': datetime.now().isoformat(),
        'total_training_samples': int(len(y_val) / (1 - VALIDATION_SPLIT)) if VALIDATION_SPLIT > 0 else 0,
        'total_validation_samples': int(len(y_val)),
        'classes': {
            '0': 'HEM (Normal/Healthy)',
            '1': 'ALL (Acute Lymphoblastic Leukemia)'
        }
    }
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  ✓ Metrics saved to {METRICS_PATH}")
    
    return metrics


def save_training_plots(history):
    """Save training history plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, 'training_history.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Training plots saved to {plot_path}")
    
    # Save history as JSON
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=2)
    print(f"  ✓ Training history saved to {HISTORY_PATH}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*60)
    print("  🩸 BLOOD CANCER DETECTION — MODEL TRAINING")
    print("  Architecture: ResNet50 + Transfer Learning")
    print(f"  Device: {'GPU' if USE_GPU_OPTIMIZATIONS else 'CPU'}")
    print(f"  TensorFlow: {tf.__version__}")
    print("="*60)
    
    # Check dataset exists
    if not os.path.exists(TRAIN_DIR):
        print(f"\n  ❌ Dataset not found at: {TRAIN_DIR}")
        print(f"  Please ensure the C-NMC_Leukemia dataset is at:")
        print(f"  {DATASET_DIR}")
        sys.exit(1)
    
    # Load training data
    X_train, y_train = load_training_data()
    
    # Load or create validation data
    X_val, y_val = load_validation_data()
    
    if X_val is None:
        # Split training data
        print("\n  Splitting training data (80/20)...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=VALIDATION_SPLIT,
            random_state=42,
            stratify=y_train
        )
    
    print(f"\n  Final split: Train={len(X_train)}, Val={len(X_val)}")
    
    # Build model
    model = build_model()
    
    # Train
    history = train_model(model, X_train, y_train, X_val, y_val)
    
    # Save plots
    save_training_plots(history)
    
    # Evaluate
    metrics = evaluate_model(model, X_val, y_val)
    
    # Final save
    model.save(MODEL_PATH)
    print(f"\n  ✓ Final model saved to {MODEL_PATH}")
    
    print("\n" + "="*60)
    print("  ✅ TRAINING COMPLETE!")
    print(f"  Model:    {MODEL_PATH}")
    print(f"  Accuracy: {metrics['validation_accuracy']*100:.2f}%")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
