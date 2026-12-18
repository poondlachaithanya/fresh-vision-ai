"""
FreshVision AI - Model Training Script.

Trains a MobileNetV2 transfer-learning image classifier on fruit and vegetable
images from dataset/train/ and dataset/validation/, saves the trained model and
class labels into models/, plots training metrics, and evaluates performance on
dataset/test/ with a classification report and confusion matrix.
"""

from __future__ import annotations
import json
import sys
import traceback
from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save cleanly without a GUI window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Project paths & training configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODEL_PATH = MODELS_DIR / "freshvision_mobilenetv2.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
TRAINING_PLOT_PATH = REPORTS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.2
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def _expected_structure_message() -> str:
    """Return a beginner-friendly guide showing the required dataset layout."""
    return (
        "Expected folder structure:\n"
        "  dataset/\n"
        "    train/\n"
        "      freshapples/\n"
        "        img1.jpg ...\n"
        "      rottenapples/\n"
        "        img2.jpg ...\n"
        "    validation/   (optional; if omitted, 20% of train/ is used)\n"
        "      freshapples/\n"
        "      rottenapples/\n"
        "    test/\n"
        "      freshapples/\n"
        "      rottenapples/\n"
    )


def validate_split_dir(split_dir: Path, split_name: str, min_classes: int = 2) -> list[str]:
    """Validate that a dataset split folder exists and contains non-empty class folders."""
    if not split_dir.exists():
        raise FileNotFoundError(
            f"Missing '{split_name}' directory at: {split_dir}\n\n"
            + _expected_structure_message()
        )
    if not split_dir.is_dir():
        raise NotADirectoryError(
            f"Expected '{split_dir}' to be a folder, but found a file."
        )

    class_dirs = sorted(
        [d for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith(".")],
        key=lambda p: p.name.lower(),
    )
    if len(class_dirs) < min_classes:
        raise ValueError(
            f"Invalid structure in '{split_dir}': found {len(class_dirs)} class folder(s), "
            f"need at least {min_classes}.\n"
            "Make sure images are placed inside class subfolders (e.g. freshapples/, rottenapples/), "
            "not directly inside the split folder.\n\n"
            + _expected_structure_message()
        )

    empty_classes: list[str] = []
    for class_dir in class_dirs:
        has_image = any(
            file.is_file() and file.suffix.lower() in VALID_IMAGE_EXTENSIONS
            for file in class_dir.iterdir()
        )
        if not has_image:
            empty_classes.append(class_dir.name)

    if empty_classes:
        raise ValueError(
            f"These class folders in '{split_dir}' contain no valid images "
            f"({', '.join(sorted(VALID_IMAGE_EXTENSIONS))}): {', '.join(empty_classes)}"
        )

    return [d.name for d in class_dirs]


def validate_dataset_structure() -> tuple[list[str], list[str], bool]:
    """Validate dataset/, train/, optional validation/, and test/ folders before training."""
    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found at: {DATASET_DIR}\n\n"
            + _expected_structure_message()
        )

    train_classes = validate_split_dir(TRAIN_DIR, "dataset/train", min_classes=2)
    has_validation_dir = VAL_DIR.exists()

    if has_validation_dir:
        val_classes = validate_split_dir(VAL_DIR, "dataset/validation", min_classes=2)
        missing_in_val = sorted(set(train_classes) - set(val_classes))
        extra_in_val = sorted(set(val_classes) - set(train_classes))
        if missing_in_val or extra_in_val:
            details = []
            if missing_in_val:
                details.append(f"Missing in validation/: {', '.join(missing_in_val)}")
            if extra_in_val:
                details.append(f"Extra in validation/ (not in train/): {', '.join(extra_in_val)}")
            raise ValueError(
                "Class folders in dataset/train/ and dataset/validation/ do not match.\n"
                + "\n".join(details)
            )

    test_classes = validate_split_dir(TEST_DIR, "dataset/test", min_classes=1)
    matching_test_classes = [cls for cls in train_classes if cls in set(test_classes)]
    if not matching_test_classes:
        raise ValueError(
            "None of the class folders in dataset/test/ match the classes in dataset/train/.\n"
            f"Train classes: {', '.join(train_classes)}\n"
            f"Test classes:  {', '.join(test_classes)}"
        )

    return train_classes, test_classes, has_validation_dir


def load_datasets(has_validation_dir: bool) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load training and validation datasets resized to 224x224 with prefetching."""
    if has_validation_dir:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=True,
            seed=SEED,
        )
        class_names = list(train_ds.class_names)

        val_ds = tf.keras.utils.image_dataset_from_directory(
            VAL_DIR,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            class_names=class_names,
            shuffle=False,
        )
    else:
        print(
            f"[INFO] 'dataset/validation/' not found. Creating an automatic "
            f"{int((1 - VALIDATION_SPLIT) * 100)}/{int(VALIDATION_SPLIT * 100)} "
            f"train/validation split from dataset/train/."
        )
        train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            validation_split=VALIDATION_SPLIT,
            subset="both",
            seed=SEED,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=True,
        )
        class_names = list(train_ds.class_names)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names


def build_transfer_learning_model(num_classes: int) -> tuple[keras.Model, keras.Model]:
    """Build a MobileNetV2 transfer-learning model with data augmentation."""
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    # MobileNetV2 expects pixel values scaled to [-1, 1].
    rescaling = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")

    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze pretrained ImageNet weights for initial head training.
    base_model.trainable = False

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
    x = data_augmentation(inputs)
    x = rescaling(x)
    # training=False keeps pretrained BatchNorm statistics frozen during feature extraction.
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="freshvision_mobilenetv2")
    return model, base_model


def _merge_histories(h1: dict[str, list[float]], h2: dict[str, list[float]]) -> dict[str, list[float]]:
    """Combine metric lists from initial training and fine-tuning phases."""
    merged: dict[str, list[float]] = {}
    for key in ("accuracy", "val_accuracy", "loss", "val_loss"):
        merged[key] = list(h1.get(key, [])) + list(h2.get(key, []))
    return merged


def train_model_pipeline(
    model: keras.Model,
    base_model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
) -> tuple[dict[str, list[float]], int]:
    """Train classification layers first, then fine-tune top MobileNetV2 layers."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )
    early_stop_head = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    )

    print("\n[Phase 1] Training classification head (MobileNetV2 base frozen)...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        callbacks=[early_stop_head, checkpoint_cb],
    )
    phase_1_epochs = len(history_head.history.get("loss", []))

    # Phase 2: Unfreeze top 30 layers (keeping BatchNormalization frozen) for fine-tuning.
    print("\n[Phase 2] Fine-tuning top layers of MobileNetV2...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    for layer in base_model.layers[-30:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    early_stop_ft = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=[early_stop_ft, checkpoint_cb],
    )

    # Ensure the final best-performing model is saved to MODEL_PATH.
    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    merged_history = _merge_histories(history_head.history, history_ft.history)
    return merged_history, phase_1_epochs


def save_class_names(class_names: list[str], output_path: Path) -> None:
    """Save the ordered list of class names to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved {len(class_names)} class names to: {output_path}")


def display_and_save_training_metrics(
    history: dict[str, list[float]],
    fine_tune_start_epoch: int,
    output_path: Path,
) -> None:
    """Print training/validation metrics and save accuracy & loss plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs_range = range(1, len(history["loss"]) + 1)

    print("\n--- Training & Validation Summary ---")
    print(f"Final Train Accuracy:      {history['accuracy'][-1] * 100:.2f}%")
    print(f"Final Validation Accuracy: {history['val_accuracy'][-1] * 100:.2f}%")
    print(f"Best Validation Accuracy:  {max(history['val_accuracy']) * 100:.2f}%")
    print(f"Final Train Loss:          {history['loss'][-1]:.4f}")
    print(f"Final Validation Loss:     {history['val_loss'][-1]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs_range, history["accuracy"], label="Training Accuracy", marker="o")
    axes[0].plot(epochs_range, history["val_accuracy"], label="Validation Accuracy", marker="s")
    if 0 < fine_tune_start_epoch < len(history["loss"]):
        axes[0].axvline(
            x=fine_tune_start_epoch + 0.5,
            color="gray",
            linestyle="--",
            label="Start Fine-Tuning",
        )
    axes[0].set_title("Training and Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, history["loss"], label="Training Loss", marker="o")
    axes[1].plot(epochs_range, history["val_loss"], label="Validation Loss", marker="s")
    if 0 < fine_tune_start_epoch < len(history["loss"]):
        axes[1].axvline(
            x=fine_tune_start_epoch + 0.5,
            color="gray",
            linestyle="--",
            label="Start Fine-Tuning",
        )
    axes[1].set_title("Training and Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved training graphs to: {output_path}")


def evaluate_on_test_data(
    model: keras.Model,
    train_classes: list[str],
    test_classes: list[str],
) -> None:
    """Evaluate the trained model on dataset/test/ and save classification report & matrix."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    matching_classes = [cls for cls in train_classes if cls in set(test_classes)]
    missing_in_test = sorted(set(train_classes) - set(test_classes))
    unmatched_in_test = sorted(set(test_classes) - set(train_classes))

    if missing_in_test or unmatched_in_test:
        print("\n[WARNING] dataset/test/ class folders differ from dataset/train/:")
        if missing_in_test:
            print(f"  - Trained classes missing in test/: {', '.join(missing_in_test)}")
        if unmatched_in_test:
            print(f"  - Extra folders in test/ (skipped): {', '.join(unmatched_in_test)}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=matching_classes,
        shuffle=False,
    )

    # Map local test label indices back to the trained model's class index space.
    local_to_model_idx = [train_classes.index(cls) for cls in matching_classes]
    y_true_local = np.concatenate([labels.numpy() for _, labels in test_ds], axis=0)
    y_true = np.array([local_to_model_idx[idx] for idx in y_true_local])

    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    if len(matching_classes) == len(train_classes):
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        print(f"\nTest Loss:     {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc * 100:.2f}%")
    else:
        test_acc = float(np.mean(y_true == y_pred))
        print(f"\nTest Accuracy (on {len(matching_classes)} matching classes): {test_acc * 100:.2f}%")

    evaluated_indices = local_to_model_idx
    report_text = classification_report(
        y_true,
        y_pred,
        labels=evaluated_indices,
        target_names=matching_classes,
        zero_division=0,
    )
    print("\n--- Classification Report ---\n")
    print(report_text)

    with CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write("FreshVision AI - Test Evaluation Report\n")
        f.write(f"Test Accuracy: {test_acc * 100:.2f}%\n\n")
        f.write(report_text)
    print(f"Saved classification report to: {CLASSIFICATION_REPORT_PATH}")

    cm = confusion_matrix(y_true, y_pred, labels=evaluated_indices)
    fig_size = max(8, len(matching_classes) * 0.65)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_title("FreshVision AI - Test Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    tick_positions = np.arange(len(matching_classes))
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(matching_classes, rotation=45, ha="right")
    ax.set_yticklabels(matching_classes)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")


def main() -> None:
    """Run dataset validation, MobileNetV2 training, plotting, and test evaluation."""
    try:
        print("Validating dataset structure...")
        train_classes, test_classes, has_validation_dir = validate_dataset_structure()
        print(f"Found {len(train_classes)} classes: {', '.join(train_classes)}")

        print("Loading training and validation images (224x224)...")
        train_ds, val_ds, class_names = load_datasets(has_validation_dir)
        save_class_names(class_names, CLASS_NAMES_PATH)

        print("Building MobileNetV2 transfer-learning model...")
        model, base_model = build_transfer_learning_model(num_classes=len(class_names))
        model.summary()

        history, phase_1_epochs = train_model_pipeline(model, base_model, train_ds, val_ds)
        print(f"\nTrained model saved to: {MODEL_PATH}")

        display_and_save_training_metrics(history, phase_1_epochs, TRAINING_PLOT_PATH)
          
       # Load best checkpointed model for final test evaluation.
        best_model = keras.models.load_model(MODEL_PATH)
        evaluate_on_test_data(best_model, class_names, test_classes)

    except Exception:
        print("\n[ERROR] FreshVision AI encountered an unexpected error:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()