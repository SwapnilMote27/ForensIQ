"""
cnn_model.py - Deep Learning Forgery Detection with Transfer Learning
======================================================================

THEORY:
-------
WHY TRANSFER LEARNING?
- Training a deep CNN from scratch needs millions of labeled images
- Forgery datasets (CASIA, COVERAGE) have only ~10,000 images
- Pre-trained models (ImageNet-trained ResNet50, VGG16) already know low-level
  features: edges, textures, gradients — exactly what forgery detection needs
- We FREEZE early layers (keep ImageNet features) and only train the top layers

WHY ResNet50?
- "Residual Networks" solve the VANISHING GRADIENT problem
- Vanishing gradient: in deep networks, gradients become exponentially small
  as they backpropagate, making early layers learn nothing
- ResNet's SKIP CONNECTIONS allow gradients to flow directly through:
    x → [Conv→BN→ReLU→Conv→BN] → + x → ReLU
  The '+x' is the residual connection — gradient flows around the block
- 50 layers: deep enough to learn complex forgery patterns, not too deep to overfit

WHY VGG16?
- Simpler architecture: 16 layers with 3x3 convolutions throughout
- Excellent at texture analysis (forgery leaves texture inconsistencies)
- Complements ResNet by capturing different feature types

FEATURE FUSION:
- ResNet50 captures structural/semantic features
- VGG16 captures texture/local features
- Concatenating both gives richer representation than either alone
- Combined Dense head makes final binary decision

SPEED OPTIMIZATIONS (20 epochs version):
- Default epochs = 20 (was 50)
- EarlyStopping patience = 5 (was 10) - stops sooner if not improving
- ReduceLROnPlateau patience = 3 (was 5) - adjusts LR faster
- Fewer unfrozen layers = faster per-epoch computation
- ETA timer shows time remaining after every epoch
"""

import os
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    LambdaCallback,
)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GRPC_VERBOSITY'] = 'ERROR'

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------------------------------
# Model Architecture
# ------------------------------------------------------------------
class ForgeryDetectionCNN:
    """
    Dual-branch CNN combining ResNet50 + VGG16 for forgery detection.

    Architecture:
        Input (224x224x3)
            |-- ResNet50 (frozen except last 10 layers) -> GlobalAvgPool -> 2048-dim
            |-- VGG16   (frozen except last 2 layers)  -> GlobalAvgPool -> 512-dim
                        |
                   Concatenate -> 2560-dim
                        |
                   Dense(512) -> BatchNorm -> ReLU -> Dropout(0.5)
                        |
                   Dense(256) -> BatchNorm -> ReLU -> Dropout(0.3)
                        |
                   Dense(1) -> Sigmoid -> P(forged) in [0,1]
    """

    def __init__(self, input_shape=(224, 224, 3), dropout_rate=0.5, learning_rate=1e-4):
        self.input_shape   = input_shape
        self.dropout_rate  = dropout_rate
        self.learning_rate = learning_rate
        self.model         = None
        self.history       = None
        self._train_start  = None

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self) -> Model:
        """Build and compile the dual-branch model."""
        inputs = keras.Input(shape=self.input_shape, name="input_image")

        # ---- Branch 1: ResNet50 ----
        resnet_base = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=self.input_shape,
        )
        resnet_base.trainable = False
        # Unfreeze last 10 layers only (SPEED: was 20)
        for layer in resnet_base.layers[-10:]:
            layer.trainable = True

        resnet_out = resnet_base(inputs, training=False)
        resnet_gap = layers.GlobalAveragePooling2D(name="resnet_gap")(resnet_out)
        # Shape: (batch, 2048)

        # ---- Branch 2: VGG16 ----
        vgg_base = VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=self.input_shape,
        )
        vgg_base.trainable = False
        # Unfreeze last 2 layers only (SPEED: was 4)
        for layer in vgg_base.layers[-2:]:
            layer.trainable = True

        vgg_out = vgg_base(inputs, training=False)
        vgg_gap = layers.GlobalAveragePooling2D(name="vgg_gap")(vgg_out)
        # Shape: (batch, 512)

        # ---- Feature Fusion ----
        fused = layers.Concatenate(name="feature_fusion")([resnet_gap, vgg_gap])
        # Shape: (batch, 2560)

        # ---- Classification Head ----
        x = layers.Dense(512, name="dense_512")(fused)
        x = layers.BatchNormalization(name="bn_512")(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(self.dropout_rate, name="dropout_512")(x)

        x = layers.Dense(256, name="dense_256")(x)
        x = layers.BatchNormalization(name="bn_256")(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(self.dropout_rate * 0.6, name="dropout_256")(x)

        output = layers.Dense(1, activation="sigmoid", name="output")(x)

        self.model = Model(inputs=inputs, outputs=output, name="ForgeryDetector")

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
                keras.metrics.AUC(name="auc"),
            ],
        )

        return self.model

    def summary(self):
        if self.model:
            self.model.summary()

    # ------------------------------------------------------------------
    # Data Generators
    # ------------------------------------------------------------------
    def create_generators(self, train_dir, val_dir, test_dir, batch_size=32):
        """
        Create data generators.
        Augmentation on train only — val/test only normalized.
        """
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            brightness_range=[0.85, 1.15],
            shear_range=0.05,
            fill_mode="nearest",
        )

        val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

        train_gen = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode="binary",
            shuffle=True,
            seed=42,
        )

        val_gen = val_test_datagen.flow_from_directory(
            val_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode="binary",
            shuffle=False,
        )

        test_gen = val_test_datagen.flow_from_directory(
            test_dir,
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode="binary",
            shuffle=False,
        )

        return train_gen, val_gen, test_gen

    # ------------------------------------------------------------------
    # Training  —  20 epochs default
    # ------------------------------------------------------------------
    def train(self, train_gen, val_gen, epochs=20, model_save_path="models/best_model.h5"):
        """
        Train with speed-optimized settings for 20 epochs.

        Key changes vs 50-epoch version:
          epochs          : 20  (was 50)
          EarlyStopping   : patience=5  (was 10)
          ReduceLROnPlateau: patience=3 (was 5)
          ETA timer       : prints time remaining after each epoch
        """
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

        self._train_start = time.time()

        # ETA timer callback
        def epoch_timer(epoch, logs):
            elapsed   = time.time() - self._train_start
            avg_time  = elapsed / (epoch + 1)
            remaining = avg_time * (epochs - epoch - 1)
            m = int(remaining // 60)
            s = int(remaining % 60)
            acc  = logs.get("accuracy", 0)
            vacc = logs.get("val_accuracy", 0)
            vauc = logs.get("val_auc", 0)
            print(
                f"  --> Epoch {epoch+1}/{epochs} | "
                f"acc={acc:.3f} val_acc={vacc:.3f} val_auc={vauc:.3f} | "
                f"ETA: {m}m {s}s"
            )

        callbacks = [
            EarlyStopping(
                monitor="val_auc",
                patience=5,                 # stops after 5 stagnant epochs
                restore_best_weights=True,
                mode="max",
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,                 # reduces LR after 3 stagnant epochs
                min_lr=1e-7,
                verbose=1,
            ),
            ModelCheckpoint(
                filepath=model_save_path,
                monitor="val_auc",
                save_best_only=True,
                mode="max",
                verbose=1,
            ),
            LambdaCallback(on_epoch_end=epoch_timer),
        ]

        # Class weights for imbalanced dataset
        n_forged    = int(train_gen.classes.sum())
        n_authentic = len(train_gen.classes) - n_forged
        total       = n_forged + n_authentic
        class_weight = {
            0: total / (2 * n_authentic),
            1: total / (2 * n_forged),
        }

        # Print training info
        print("\n" + "=" * 60)
        print("  TRAINING CONFIGURATION")
        print("=" * 60)
        print(f"  Max epochs     : {epochs}")
        print(f"  Batch size     : {train_gen.batch_size}")
        print(f"  Learning rate  : {self.learning_rate}")
        print(f"  Train samples  : {total}  (Auth={n_authentic}, Forged={n_forged})")
        print(f"  Val samples    : {len(val_gen.classes)}")
        print(f"  EarlyStopping  : patience=5 (may finish in fewer than {epochs} epochs)")
        print(f"  Saving to      : {model_save_path}")
        print("=" * 60 + "\n")

        self.history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )

        # Final summary
        actual_epochs = len(self.history.history["loss"])
        total_time    = time.time() - self._train_start
        best_auc      = max(self.history.history.get("val_auc", [0]))

        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE")
        print("=" * 60)
        print(f"  Epochs run     : {actual_epochs} / {epochs}")
        print(f"  Total time     : {int(total_time // 60)}m {int(total_time % 60)}s")
        print(f"  Best val AUC   : {best_auc:.4f}")
        print(f"  Model saved    : {model_save_path}")
        print("=" * 60 + "\n")

        return self.history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, test_gen) -> dict:
        """Evaluate on test set and print results table."""
        print("\nRunning evaluation on test set...")
        y_pred_prob = self.model.predict(test_gen, verbose=1).flatten()
        y_pred      = (y_pred_prob >= 0.5).astype(int)
        y_true      = test_gen.classes

        report = classification_report(
            y_true, y_pred,
            target_names=["Authentic", "Forged"],
            output_dict=True,
        )
        cm  = confusion_matrix(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred_prob)
        fpr, tpr, _ = roc_curve(y_true, y_pred_prob)

        # Print results
        print("\n" + "=" * 50)
        print("  TEST SET RESULTS")
        print("=" * 50)
        print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print(f"  {'-'*44}")
        for cls in ["Authentic", "Forged"]:
            m = report[cls]
            print(f"  {cls:<12} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1-score']:>10.4f}")
        print(f"  {'-'*44}")
        print(f"  {'Accuracy':<12} {report['accuracy']:>10.4f}")
        print(f"  {'AUC-ROC':<12} {auc:>10.4f}")
        tn, fp, fn, tp = cm.ravel()
        print(f"\n  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
        print("=" * 50)

        return {
            "classification_report": report,
            "confusion_matrix": cm,
            "auc": auc,
            "fpr": fpr,
            "tpr": tpr,
            "y_pred_prob": y_pred_prob,
            "y_true": y_true,
        }

    def predict_single(self, image_path: str) -> dict:
        """Predict forgery probability for a single image."""
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        img = load_img(image_path, target_size=self.input_shape[:2])
        arr = img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)
        prob = float(self.model.predict(arr, verbose=0)[0][0])
        return {
            "forgery_probability": prob,
            "is_forged": prob >= 0.5,
            "confidence": prob if prob >= 0.5 else 1 - prob,
        }

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def plot_training_history(self, save_path=None):
        if self.history is None:
            raise ValueError("No training history. Run train() first.")

        actual_epochs = len(self.history.history["loss"])
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(
            f"Training History  ({actual_epochs} epochs ran)",
            fontsize=14, fontweight="bold"
        )

        metrics = [("loss", "Loss"), ("accuracy", "Accuracy"), ("auc", "AUC-ROC")]

        for ax, (metric, title) in zip(axes, metrics):
            train_v = self.history.history[metric]
            val_v   = self.history.history[f"val_{metric}"]
            ep_range = range(1, len(train_v) + 1)

            ax.plot(ep_range, train_v, label="Train",      linewidth=2,
                    color="#3498db", marker="o", markersize=4)
            ax.plot(ep_range, val_v,   label="Validation", linewidth=2,
                    color="#e74c3c", linestyle="--", marker="s", markersize=4)

            # Mark best epoch
            best_ep = int(np.argmin(val_v) if metric == "loss" else np.argmax(val_v)) + 1
            ax.axvline(best_ep, color="green", linestyle=":", linewidth=1.5,
                       label=f"Best epoch {best_ep}")
            ax.scatter([best_ep], [val_v[best_ep - 1]], color="green", s=80, zorder=5)

            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Saved: {save_path}")
        plt.show()

    def plot_confusion_matrix(self, eval_results, save_path=None):
        cm     = eval_results["confusion_matrix"]
        labels = ["Authentic", "Forged"]

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels,
            ax=ax, annot_kws={"size": 18},
            linewidths=0.5, linecolor="gray",
        )
        ax.set_ylabel("True Label", fontsize=13)
        ax.set_xlabel("Predicted Label", fontsize=13)
        ax.set_title(
            f"Confusion Matrix\n"
            f"AUC={eval_results['auc']:.4f}  "
            f"Acc={eval_results['classification_report']['accuracy']:.4f}",
            fontsize=13,
        )
        tn, fp, fn, tp = cm.ravel()
        ax.text(0.5, -0.12, f"TP={tp}  TN={tn}  FP={fp}  FN={fn}",
                transform=ax.transAxes, ha="center", fontsize=11, color="gray")

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Saved: {save_path}")
        plt.show()

    def plot_roc_curve(self, eval_results, save_path=None):
        fpr, tpr, auc = eval_results["fpr"], eval_results["tpr"], eval_results["auc"]

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.fill_between(fpr, tpr, alpha=0.08, color="darkorange")
        ax.plot(fpr, tpr, color="darkorange", lw=2.5, label=f"ROC (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random (AUC=0.5)")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curve — CNN Forgery Detector", fontsize=14)
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)

        opt = np.argmax(tpr - fpr)
        ax.annotate(
            f"Best threshold\n({fpr[opt]:.2f}, {tpr[opt]:.2f})",
            xy=(fpr[opt], tpr[opt]), xytext=(0.5, 0.35),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=10, color="red",
        )

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Saved: {save_path}")
        plt.show()

    def save(self, path):
        self.model.save(path)
        print(f"Model saved -> {path}")

    def load(self, path):
        self.model = keras.models.load_model(path)
        print(f"Model loaded <- {path}")


# ------------------------------------------------------------------
# Hyperparameter Search
# ------------------------------------------------------------------
class CNNHyperparamSearch:
    def __init__(self, train_dir, val_dir):
        self.train_dir = train_dir
        self.val_dir   = val_dir

    def run(self, n_trials=6):
        from itertools import product
        param_grid = {
            "learning_rate": [1e-4, 1e-3],
            "dropout_rate":  [0.3, 0.5],
            "batch_size":    [32, 64],
        }
        results = []
        combos  = list(product(*param_grid.values()))[:n_trials]
        keys    = list(param_grid.keys())

        for i, combo in enumerate(combos):
            params = dict(zip(keys, combo))
            print(f"\n[{i+1}/{len(combos)}] Trying: {params}")
            d = ForgeryDetectionCNN(
                learning_rate=params["learning_rate"],
                dropout_rate=params["dropout_rate"],
            )
            d.build()
            tg, vg, _ = d.create_generators(
                self.train_dir, self.val_dir, self.val_dir,
                batch_size=params["batch_size"],
            )
            h = d.model.fit(tg, validation_data=vg, epochs=3, verbose=0)
            val_auc = max(h.history.get("val_auc", [0]))
            params["val_auc"] = val_auc
            results.append(params)
            print(f"  -> Val AUC: {val_auc:.4f}")

        results.sort(key=lambda x: x["val_auc"], reverse=True)
        print(f"\nBest params: {results[0]}")
        return results


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train CNN forgery detector (20 epochs)")
    parser.add_argument("--train_dir",  required=True)
    parser.add_argument("--val_dir",    required=True)
    parser.add_argument("--test_dir",   required=True)
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--save_path",  default="models/best_model.h5")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  ForensIQ CNN Trainer  (20-epoch fast mode)")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"  Save to    : {args.save_path}")
    print(f"{'='*60}\n")

    detector = ForgeryDetectionCNN(learning_rate=args.lr)
    detector.build()

    train_gen, val_gen, test_gen = detector.create_generators(
        args.train_dir, args.val_dir, args.test_dir, args.batch_size
    )

    detector.train(train_gen, val_gen, epochs=args.epochs, model_save_path=args.save_path)
    detector.plot_training_history(save_path="plots/training_history.png")

    results = detector.evaluate(test_gen)
    detector.plot_confusion_matrix(results, save_path="plots/confusion_matrix.png")
    detector.plot_roc_curve(results, save_path="plots/roc_curve.png")

    print("\nDone! Check plots/ folder for graphs.")
