"""
Blood Cancer Detection - Model Training Script
================================================
Trains a ResNet50-based classifier to distinguish between
ALL (Acute Lymphoblastic Leukemia) and HEM (healthy) blood cells.

Uses the C-NMC Leukemia dataset with two-phase transfer learning:
  Phase 1: Train only the classification head (base frozen)
  Phase 2: Fine-tune the top ResNet50 layers with a lower LR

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
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


# -------------------------------------------------------------------
# Settings — tweak these as needed
# -------------------------------------------------------------------
IMG_SIZE = 128
BATCH_SIZE = 32               # works well on most GPUs (reduce to 16 if you run out of VRAM)
PHASE1_EPOCHS = 10            # frozen base, just training the head
PHASE2_EPOCHS = 15            # fine-tuning the top ResNet layers
LEARNING_RATE = 1e-4
FINE_TUNE_LR = 2e-5           # lower rate so we don't wreck the pretrained weights
VALIDATION_SPLIT = 0.2        # only used if separate validation set isn't found
FREEZE_UNTIL = 143            # freeze ResNet50 layers 0-142 during Phase 2

# Paths (everything is relative to this script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, '..', 'C-NMC_Leukemia')
TRAIN_DIR = os.path.join(DATASET_DIR, 'training_data')
VALID_DIR = os.path.join(DATASET_DIR, 'validation_data')
MODEL_DIR = os.path.join(SCRIPT_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'blood_cancer_model.h5')
HISTORY_PATH = os.path.join(MODEL_DIR, 'training_history.json')
METRICS_PATH = os.path.join(MODEL_DIR, 'model_metrics.json')
PLOTS_PATH = os.path.join(MODEL_DIR, 'training_history.png')


# -------------------------------------------------------------------
# GPU setup
# -------------------------------------------------------------------
def setup_gpu():
    """Check for GPU and configure memory growth so TF doesn't hog all VRAM."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  Found {len(gpus)} GPU(s):")
        for gpu in gpus:
            print(f"    - {gpu.name}")
            # let TF grab memory as needed instead of all at once
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass  # already been set, no big deal
    else:
        print("  No GPU found — training on CPU (this will be slow!)")
    return len(gpus) > 0


# -------------------------------------------------------------------
# Data loading
# -------------------------------------------------------------------
def load_images_from_training_folds():
    """
    Walk through the training_data folder structure:
      training_data/fold_X/all/*.bmp  -> label 1 (cancer)
      training_data/fold_X/hem/*.bmp  -> label 0 (normal)
    Returns numpy arrays of images and labels.
    """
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
    print(f"  Total:         {len(all_paths) + len(hem_paths)} images")
    print(f"  Imbalance:     {len(all_paths)/max(len(hem_paths),1):.2f} : 1")

    # now actually load and resize every image
    print("\n  Reading images from disk...")
    images, labels = [], []

    for i, path in enumerate(all_paths):
        if (i + 1) % 1000 == 0:
            print(f"    ALL: {i+1}/{len(all_paths)}")
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(1)

    for i, path in enumerate(hem_paths):
        if (i + 1) % 1000 == 0:
            print(f"    HEM: {i+1}/{len(hem_paths)}")
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(0)

    X = np.array(images, dtype=np.float32) / 255.0
    y = np.array(labels)

    print(f"\n  Loaded {X.shape[0]} images -> shape {X.shape}")
    print(f"  ALL={np.sum(y==1)}, HEM={np.sum(y==0)}")
    return X, y


def load_validation_set():
    """
    Load the separate validation split if the CSV file exists.
    Returns (images, labels) or (None, None) if not available.
    """
    csv_path = os.path.join(VALID_DIR, 'C-NMC_test_prelim_phase_data_labels.csv')
    img_dir = os.path.join(VALID_DIR, 'C-NMC_test_prelim_phase_data')

    if not os.path.exists(csv_path):
        print("  Validation CSV not found — will split from training data instead.")
        return None, None

    print("\n" + "=" * 60)
    print("  LOADING VALIDATION DATA")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    print(f"  {len(df)} validation samples listed in CSV")

    images, labels = [], []
    for idx, row in df.iterrows():
        if (idx + 1) % 500 == 0:
            print(f"    {idx+1}/{len(df)}")
        img_path = os.path.join(img_dir, row['new_names'])
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(row['labels'])

    X_val = np.array(images, dtype=np.float32) / 255.0
    y_val = np.array(labels)
    print(f"  Loaded {len(X_val)} images  (ALL={np.sum(y_val==1)}, HEM={np.sum(y_val==0)})")
    return X_val, y_val


# -------------------------------------------------------------------
# Model building
# -------------------------------------------------------------------
def build_resnet50_model(freeze_all_base=True):
    """
    ResNet50 backbone + custom classification head.
    When freeze_all_base is True, the entire ResNet is frozen (Phase 1).
    """
    print("\n" + "=" * 60)
    print("  BUILDING MODEL")
    print("=" * 60)

    base = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    if freeze_all_base:
        for layer in base.layers:
            layer.trainable = False
        print("  All base layers frozen (Phase 1 setup)")

    # classification head
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    trainable_count = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    total_count = sum(tf.keras.backend.count_params(w) for w in model.weights)
    print(f"  Total params:     {total_count:,}")
    print(f"  Trainable:        {trainable_count:,}")
    print(f"  Frozen:           {total_count - trainable_count:,}")

    return model, base


def get_augmentor():
    """Standard augmentation pipeline for microscopy images."""
    return ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )


# -------------------------------------------------------------------
# Training (two-phase)
# -------------------------------------------------------------------
def run_phase1(model, X_train, y_train, X_val, y_val, class_weights, augmentor):
    """Phase 1: train only the classification head with the base frozen."""
    print("\n" + "=" * 60)
    print("  PHASE 1 — Training Classification Head (base frozen)")
    print("=" * 60)
    print(f"  Epochs:     {PHASE1_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  LR:         {LEARNING_RATE}")

    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1),
    ]

    t0 = time.time()
    history = model.fit(
        augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=PHASE1_EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - t0

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n  Phase 1 done in {elapsed/60:.1f} min")
    print(f"  Val accuracy: {val_acc*100:.2f}%")

    return history, elapsed


def run_phase2(model, base_model, X_train, y_train, X_val, y_val, class_weights, augmentor):
    """Phase 2: unfreeze the top ResNet layers and fine-tune with a lower LR."""
    print("\n" + "=" * 60)
    print("  PHASE 2 — Fine-Tuning Top ResNet50 Layers")
    print("=" * 60)

    # unfreeze layers from FREEZE_UNTIL onward
    for layer in base_model.layers[:FREEZE_UNTIL]:
        layer.trainable = False
    for layer in base_model.layers[FREEZE_UNTIL:]:
        layer.trainable = True

    unfrozen = len(base_model.layers) - FREEZE_UNTIL
    trainable_count = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"  Unfrozen {unfrozen} layers (from layer {FREEZE_UNTIL}+)")
    print(f"  Trainable params now: {trainable_count:,}")
    print(f"  Fine-tune LR: {FINE_TUNE_LR}")

    # recompile with the lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=FINE_TUNE_LR),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-8, verbose=1),
    ]

    t0 = time.time()
    history = model.fit(
        augmentor.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=PHASE2_EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    elapsed = time.time() - t0

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n  Phase 2 done in {elapsed/60:.1f} min")
    print(f"  Val accuracy: {val_acc*100:.2f}%")

    return history, elapsed


# -------------------------------------------------------------------
# Evaluation & saving
# -------------------------------------------------------------------
def evaluate_and_save_metrics(model, X_val, y_val, total_train_samples, p1_epochs, p2_epochs, class_weights):
    """Run evaluation, print results, save metrics JSON."""
    print("\n" + "=" * 60)
    print("  EVALUATION")
    print("=" * 60)

    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"  Val Loss:     {loss:.4f}")
    print(f"  Val Accuracy: {accuracy*100:.2f}%")

    y_probs = model.predict(X_val, verbose=0)
    y_pred = (y_probs > 0.5).astype(int).flatten()

    # classification report
    target_names = ['HEM (Normal)', 'ALL (Cancer)']
    report_dict = classification_report(y_val, y_pred, target_names=target_names, output_dict=True)

    print("\n  Classification Report:")
    print("-" * 50)
    print(classification_report(y_val, y_pred, target_names=target_names))

    # confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    print("  Confusion Matrix:")
    print(f"                  Predicted HEM   Predicted ALL")
    print(f"    Actual HEM:   TN={cm[0][0]:<6d}      FP={cm[0][1]:<6d}")
    print(f"    Actual ALL:   FN={cm[1][0]:<6d}      TP={cm[1][1]:<6d}")

    # quick sanity check
    pred_hem = np.sum(y_pred == 0)
    pred_all = np.sum(y_pred == 1)
    print(f"\n  Predictions: {pred_hem} HEM, {pred_all} ALL")
    if pred_hem == 0 or pred_all == 0:
        print("  WARNING — model is only predicting one class!")
    else:
        print("  Model is predicting both classes.")

    # save metrics
    metrics = {
        'validation_loss': float(loss),
        'validation_accuracy': float(accuracy),
        'classification_report': report_dict,
        'confusion_matrix': cm.tolist(),
        'model_architecture': 'ResNet50 + Transfer Learning (Two-Phase Fine-Tuned)',
        'image_size': IMG_SIZE,
        'training_date': datetime.now().isoformat(),
        'total_training_samples': int(total_train_samples),
        'total_validation_samples': int(len(y_val)),
        'phase1_epochs': int(p1_epochs),
        'phase2_epochs': int(p2_epochs),
        'class_weights': {str(k): float(v) for k, v in class_weights.items()},
        'classes': {
            '0': 'HEM (Normal/Healthy)',
            '1': 'ALL (Acute Lymphoblastic Leukemia)'
        },
        'training_version': 'v2_gpu'
    }

    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved -> {METRICS_PATH}")

    return metrics


def save_training_plots(history_p1, history_p2):
    """Combine both phases and save accuracy/loss plots."""
    # merge the two histories
    acc = history_p1.history['accuracy'] + history_p2.history['accuracy']
    val_acc = history_p1.history['val_accuracy'] + history_p2.history['val_accuracy']
    loss = history_p1.history['loss'] + history_p2.history['loss']
    val_loss = history_p1.history['val_loss'] + history_p2.history['val_loss']
    phase_boundary = len(history_p1.history['accuracy'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # accuracy
    ax1.plot(acc, label='Train', linewidth=2)
    ax1.plot(val_acc, label='Validation', linewidth=2)
    ax1.axvline(x=phase_boundary, color='red', linestyle='--', alpha=0.5, label='Fine-tune start')
    ax1.set_title('Accuracy (Two-Phase Training)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # loss
    ax2.plot(loss, label='Train', linewidth=2)
    ax2.plot(val_loss, label='Validation', linewidth=2)
    ax2.axvline(x=phase_boundary, color='red', linestyle='--', alpha=0.5, label='Fine-tune start')
    ax2.set_title('Loss (Two-Phase Training)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training plots saved -> {PLOTS_PATH}")

    # save raw history as JSON too
    history_dict = {
        'phase1': {k: [float(v) for v in vals] for k, vals in history_p1.history.items()},
        'phase2': {k: [float(v) for v in vals] for k, vals in history_p2.history.items()},
    }
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history_dict, f, indent=2)
    print(f"  History JSON saved  -> {HISTORY_PATH}")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    print("\n" + "=" * 60)
    print("  BLOOD CANCER DETECTION — MODEL TRAINING")
    print("  ResNet50 + Two-Phase Transfer Learning")
    print(f"  TensorFlow {tf.__version__}")
    print("=" * 60)

    has_gpu = setup_gpu()
    if not has_gpu:
        print("\n  Tip: training without a GPU will take a very long time.")
        print("  Consider using Google Colab or a cloud VM with a GPU.\n")

    # make sure the dataset is there
    if not os.path.exists(TRAIN_DIR):
        print(f"\n  ERROR: Dataset not found at {TRAIN_DIR}")
        print(f"  Make sure the C-NMC_Leukemia folder is at: {DATASET_DIR}")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # --- load data ---
    X_train, y_train = load_images_from_training_folds()
    X_val, y_val = load_validation_set()

    if X_val is None:
        print("\n  Splitting training data 80/20...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=VALIDATION_SPLIT,
            random_state=42,
            stratify=y_train
        )

    print(f"\n  Final split: {len(X_train)} train / {len(X_val)} val")

    # --- class weights (this is the big fix for the imbalance problem) ---
    weights_arr = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
    class_weights = {0: weights_arr[0], 1: weights_arr[1]}
    print(f"\n  Class weights (balanced):")
    print(f"    HEM (0): {class_weights[0]:.4f}")
    print(f"    ALL (1): {class_weights[1]:.4f}")
    print(f"    HEM samples are weighted ~{class_weights[0]/class_weights[1]:.1f}x more to fix the imbalance")

    # --- build model ---
    model, base_model = build_resnet50_model(freeze_all_base=True)
    augmentor = get_augmentor()

    # --- Phase 1: frozen base ---
    history_p1, time_p1 = run_phase1(model, X_train, y_train, X_val, y_val, class_weights, augmentor)

    # --- Phase 2: fine-tune ---
    history_p2, time_p2 = run_phase2(model, base_model, X_train, y_train, X_val, y_val, class_weights, augmentor)

    total_time = time_p1 + time_p2
    print(f"\n  Total training time: {total_time/60:.1f} minutes")

    # --- save plots & history ---
    save_training_plots(history_p1, history_p2)

    # --- evaluate ---
    p1_actual_epochs = len(history_p1.history['loss'])
    p2_actual_epochs = len(history_p2.history['loss'])
    metrics = evaluate_and_save_metrics(
        model, X_val, y_val,
        total_train_samples=len(X_train),
        p1_epochs=p1_actual_epochs,
        p2_epochs=p2_actual_epochs,
        class_weights=class_weights
    )

    # --- final save ---
    model.save(MODEL_PATH)
    print(f"\n  Model saved -> {MODEL_PATH}")

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  Accuracy: {metrics['validation_accuracy']*100:.2f}%")
    print(f"  Model:    {MODEL_PATH}")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
