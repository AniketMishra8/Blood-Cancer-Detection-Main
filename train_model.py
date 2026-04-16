"""
Blood Cancer Detection - Model Training Script
================================================
Trains a VGG19-based classifier to distinguish between
ALL (Acute Lymphoblastic Leukemia) and HEM (healthy) blood cells.

Uses the C-NMC Leukemia dataset with two-phase transfer learning:
  Phase 1: Train only the classification head (base frozen)
  Phase 2: Fine-tune the top VGG19 layers with a lower LR

Run this on a machine with a GPU for reasonable training times.
  >> python train_model.py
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
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.applications import VGG19
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


# -------------------------------------------------------------------
# Settings 
# -------------------------------------------------------------------
IMG_SIZE = 128
BATCH_SIZE = 32               
PHASE1_EPOCHS = 10            
PHASE2_EPOCHS = 15            
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5           
VALIDATION_SPLIT = 0.15        
FREEZE_UNTIL = -8            

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, '..', 'C-NMC_Leukemia')
TRAIN_DIR = os.path.join(DATASET_DIR, 'training_data')
VALID_DIR = os.path.join(DATASET_DIR, 'validation_data')
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'leukemia_vgg19_best_model.keras')
HISTORY_PATH = os.path.join(MODEL_DIR, 'training_history.json')
METRICS_PATH = os.path.join(MODEL_DIR, 'model_metrics.json')
PLOTS_ACC_PATH = os.path.join(MODEL_DIR, 'training_accuracy_plot.png')
PLOTS_LOSS_PATH = os.path.join(MODEL_DIR, 'training_loss_plot.png')


# -------------------------------------------------------------------
# GPU setup
# -------------------------------------------------------------------
def setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  Found {len(gpus)} GPU(s):")
        for gpu in gpus:
            print(f"    - {gpu.name}")
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass  
    else:
        print("  No GPU found - training on CPU (this will be slow!)")
    return len(gpus) > 0


# -------------------------------------------------------------------
# Data loading
# -------------------------------------------------------------------
def load_images_from_training_folds():
    print("\n" + "=" * 60)
    print("  LOADING TRAINING DATA")
    print("=" * 60)

    all_paths = []
    hem_paths = []

    for fold_name in sorted(os.listdir(TRAIN_DIR)):
        fold_path = os.path.join(TRAIN_DIR, fold_name)
        if not os.path.isdir(fold_path):
            continue

        for category in os.listdir(fold_path):
            cat_path = os.path.join(fold_path, category)
            if not os.path.isdir(cat_path):
                continue

            files = gb.glob(os.path.join(cat_path, '*.bmp'))
            print(f"  {fold_name}/{category}: {len(files)} images")

            if category.lower() == 'all':
                all_paths.extend(files)
            elif category.lower() == 'hem':
                hem_paths.extend(files)

    print(f"\n  ALL (cancer):  {len(all_paths)} images")
    print(f"  HEM (normal):  {len(hem_paths)} images")

    print("\n  Reading images from disk...")
    images, labels = [], []

    all_paths = all_paths[:5000] # Limiting to 5000 of each for speed in local training if needed
    hem_paths = hem_paths[:5000]

    for i, path in enumerate(all_paths):
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(1)

    for i, path in enumerate(hem_paths):
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(0)

    X = np.array(images, dtype=np.float32) 
    # VGG19 Preprocessing
    X = tf.keras.applications.vgg19.preprocess_input(X)
    y = np.array(labels)

    return X, y


# -------------------------------------------------------------------
# Model building
# -------------------------------------------------------------------
def build_vgg19_model():
    print("\n" + "=" * 60)
    print("  BUILDING VGG19 MODEL")
    print("=" * 60)

    base = VGG19(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model, base


def get_augmentor():
    return ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )


def save_training_plots(history_p1, history_p2):
    acc = history_p1.history['accuracy'] + history_p2.history['accuracy']
    val_acc = history_p1.history['val_accuracy'] + history_p2.history['val_accuracy']
    loss = history_p1.history['loss'] + history_p2.history['loss']
    val_loss = history_p1.history['val_loss'] + history_p2.history['val_loss']
    phase_boundary = len(history_p1.history['accuracy'])

    # Accuracy Plot
    plt.figure(figsize=(10, 5))
    plt.plot(acc, label='Training', color='blue', linewidth=2)
    plt.plot(val_acc, label='Validation', color='orange', linewidth=2)
    plt.axvline(x=phase_boundary, color='red', linestyle='--', alpha=0.5, label='Phase 2 Start')
    plt.title('VGG19 Model Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid()
    plt.savefig(PLOTS_ACC_PATH, dpi=150, bbox_inches='tight')
    plt.close()

    # Loss Plot
    plt.figure(figsize=(10, 5))
    plt.plot(loss, label='Training', color='red', linewidth=2)
    plt.plot(val_loss, label='Validation', color='green', linewidth=2)
    plt.axvline(x=phase_boundary, color='red', linestyle='--', alpha=0.5, label='Phase 2 Start')
    plt.title('VGG19 Model Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.savefig(PLOTS_LOSS_PATH, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    setup_gpu()

    if not os.path.exists(TRAIN_DIR):
        print(f"\n  ERROR: Dataset not found at {TRAIN_DIR}")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y = load_images_from_training_folds()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=VALIDATION_SPLIT,
        random_state=42,
        stratify=y
    )

    weights_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
    class_weights = {0: weights_arr[0], 1: weights_arr[1]}

    model, base_model = build_vgg19_model()
    augmentor = get_augmentor()
    augmentor.fit(X_train)

    # Phase 1
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    
    print("\n=== PHASE 1: Training classification head (base frozen) ===")
    history_p1 = model.fit(
        augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=[checkpoint, EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)],
        verbose=1
    )

    # Phase 2
    print("\n=== PHASE 2: Fine-Tuning Top VGG19 Layers ===")
    for layer in base_model.layers[FREEZE_UNTIL:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LR),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history_p2 = model.fit(
        augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=PHASE2_EPOCHS,
        class_weight=class_weights,
        callbacks=[checkpoint, ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1), EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)],
        verbose=1
    )

    save_training_plots(history_p1, history_p2)
    print("\n  TRAINING COMPLETE! Data saved to models dir.")

if __name__ == '__main__':
    main()
