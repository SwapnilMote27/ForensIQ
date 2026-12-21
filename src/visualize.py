"""
visualize.py - Descriptive Statistics and Data Visualization
=============================================================
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional
from PIL import Image
import cv2

plt.rcParams.update({
    "figure.dpi": 120,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ------------------------------------------------------------------
# Dataset Statistics
# ------------------------------------------------------------------
class DatasetAnalyzer:
    """Compute and visualize comprehensive dataset statistics."""

    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self.stats_df = None

    def compute_stats(self) -> pd.DataFrame:
        """Compute per-image statistics across the dataset."""
        records = []
        sift = cv2.SIFT_create()

        for split in ["train", "val", "test"]:
            for cls in ["authentic", "forged"]:
                img_dir = os.path.join(self.dataset_dir, split, cls)
                if not os.path.exists(img_dir):
                    continue

                for img_path in Path(img_dir).glob("*"):
                    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                        continue

                    try:
                        img = Image.open(str(img_path)).convert("RGB")
                        arr = np.array(img)
                        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

                        # SIFT keypoints
                        kps, _ = sift.detectAndCompute(gray, None)

                        record = {
                            "path": str(img_path),
                            "split": split,
                            "label": cls,
                            "is_forged": int(cls == "forged"),
                            "width": img.width,
                            "height": img.height,
                            "aspect_ratio": img.width / img.height,
                            "file_size_kb": img_path.stat().st_size / 1024,
                            "color_mean_r": float(arr[:, :, 0].mean()),
                            "color_mean_g": float(arr[:, :, 1].mean()),
                            "color_mean_b": float(arr[:, :, 2].mean()),
                            "color_std": float(arr.std()),
                            "num_keypoints": len(kps),
                            "brightness": float(gray.mean()),
                        }
                        records.append(record)
                    except Exception as e:
                        pass

        self.stats_df = pd.DataFrame(records)
        return self.stats_df

def print_summary(self):
    """Print descriptive statistics."""
    if self.stats_df is None:
        self.compute_stats()
    
    df = self.stats_df  # <-- THIS LINE WAS MISSING
    
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print("\n📊 Class Distribution:")
    print(df.groupby(["split", "label"]).size().to_string())

    print("\n📐 Image Dimensions (authentic vs forged):")
    print(df.groupby("label")[["width", "height", "aspect_ratio"]].describe().to_string())

    print("\n📂 File Size (KB):")
    print(df.groupby("label")["file_size_kb"].describe().to_string())

    print("\n🔍 SIFT Keypoints:")
    print(df.groupby("label")["num_keypoints"].describe().to_string())

    print("\n🎨 Color Statistics:")
    print(df.groupby("label")[["color_mean_r", "color_mean_g", "color_mean_b", "color_std"]].mean().to_string())

# ------------------------------------------------------------------
# Visualization Functions
# ------------------------------------------------------------------
class DatasetVisualizer:
    """Create all dataset visualizations."""

    def __init__(self, df: pd.DataFrame, output_dir: str = "plots"):
        self.df = df
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ---- 1. Class Distribution Bar Chart ----
    def plot_class_distribution(self):
        """Bar chart: authentic vs forged counts per split."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Overall
        counts = self.df["label"].value_counts()
        colors = ["#2ecc71", "#e74c3c"]
        axes[0].bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="black")
        for i, (label, count) in enumerate(counts.items()):
            axes[0].text(i, count + 30, f"n={count}\n({count/len(self.df)*100:.1f}%)",
                        ha="center", fontsize=11, fontweight="bold")
        axes[0].set_title("Overall Class Distribution", fontsize=14, fontweight="bold")
        axes[0].set_ylabel("Number of Images")
        axes[0].set_ylim(0, counts.max() * 1.2)

        # By split
        split_counts = self.df.groupby(["split", "label"]).size().unstack(fill_value=0)
        split_counts.plot(kind="bar", ax=axes[1], color=colors, edgecolor="black",
                          rot=0, width=0.6)
        axes[1].set_title("Class Distribution by Split", fontsize=14, fontweight="bold")
        axes[1].set_ylabel("Number of Images")
        axes[1].legend(["Authentic", "Forged"])
        axes[1].set_xlabel("Split")

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "class_distribution.png"), bbox_inches="tight")
        plt.show()
        print("✓ Saved: class_distribution.png")

    # ---- 2. Image Dimension Histograms ----
    def plot_dimension_distributions(self):
        """Histograms of image widths and heights."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for i, (label, color) in enumerate([("authentic", "#2ecc71"), ("forged", "#e74c3c")]):
            subset = self.df[self.df["label"] == label]

            # Width histogram
            axes[i, 0].hist(subset["width"], bins=30, color=color, edgecolor="black",
                            alpha=0.85, label=label.capitalize())
            axes[i, 0].axvline(subset["width"].mean(), color="navy", linestyle="--",
                               linewidth=2, label=f"Mean={subset['width'].mean():.0f}")
            axes[i, 0].axvline(subset["width"].median(), color="orange", linestyle=":",
                               linewidth=2, label=f"Median={subset['width'].median():.0f}")
            axes[i, 0].set_title(f"{label.capitalize()} — Image Width Distribution")
            axes[i, 0].set_xlabel("Width (pixels)")
            axes[i, 0].set_ylabel("Count")
            axes[i, 0].legend()

            # File size histogram
            axes[i, 1].hist(subset["file_size_kb"], bins=30, color=color, edgecolor="black",
                            alpha=0.85)
            axes[i, 1].axvline(subset["file_size_kb"].mean(), color="navy", linestyle="--",
                               linewidth=2, label=f"Mean={subset['file_size_kb'].mean():.1f} KB")
            axes[i, 1].set_title(f"{label.capitalize()} — File Size Distribution")
            axes[i, 1].set_xlabel("File Size (KB)")
            axes[i, 1].set_ylabel("Count")
            axes[i, 1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "dimension_distributions.png"), bbox_inches="tight")
        plt.show()

    # ---- 3. Keypoint Boxplots ----
    def plot_keypoint_distribution(self):
        """Boxplot of SIFT keypoints: authentic vs forged."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Boxplot
        data = [
            self.df[self.df["label"] == "authentic"]["num_keypoints"].values,
            self.df[self.df["label"] == "forged"]["num_keypoints"].values,
        ]
        bp = axes[0].boxplot(data, labels=["Authentic", "Forged"],
                             patch_artist=True, notch=True)
        for patch, color in zip(bp["boxes"], ["#2ecc71", "#e74c3c"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        axes[0].set_title("SIFT Keypoints: Authentic vs Forged", fontsize=13, fontweight="bold")
        axes[0].set_ylabel("Number of SIFT Keypoints")
        axes[0].grid(True, alpha=0.3)

        # Violin plot (shows distribution shape better)
        parts = axes[1].violinplot(data, positions=[1, 2], showmeans=True, showmedians=True)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(["#2ecc71", "#e74c3c"][i])
            pc.set_alpha(0.7)

        axes[1].set_xticks([1, 2])
        axes[1].set_xticklabels(["Authentic", "Forged"])
        axes[1].set_title("Keypoint Distribution (Violin)", fontsize=13, fontweight="bold")
        axes[1].set_ylabel("Number of SIFT Keypoints")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "keypoint_distribution.png"), bbox_inches="tight")
        plt.show()

    # ---- 4. Feature Correlation Heatmap ----
    def plot_correlation_heatmap(self):
        """Heatmap of feature correlations."""
        numeric_cols = [
            "width", "height", "aspect_ratio", "file_size_kb",
            "color_std", "num_keypoints", "brightness", "is_forged",
        ]
        available = [c for c in numeric_cols if c in self.df.columns]

        corr_matrix = self.df[available].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix), k=1)  # Show lower triangle only

        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            square=True,
            linewidths=0.5,
            mask=~mask,  # lower triangle
            annot_kws={"size": 10},
        )
        ax.set_title("Feature Correlation Matrix\n(Green=positive, Red=negative correlation)",
                     fontsize=13, fontweight="bold")

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "correlation_heatmap.png"), bbox_inches="tight")
        plt.show()

    # ---- 5. Model Comparison Bar Chart ----
    @staticmethod
    def plot_model_comparison(results: Dict, save_path: str = None):
        """
        Side-by-side comparison of all detection methods.
        
        results format:
        {
            "ELA": {"accuracy": 0.78, "precision": 0.80, "recall": 0.75, "f1": 0.77, "auc": 0.83, "time_ms": 45},
            "SIFT": {...},
            "CNN": {...},
            "Ensemble": {...}
        }
        """
        methods = list(results.keys())
        metrics = ["accuracy", "precision", "recall", "f1", "auc"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

        x = np.arange(len(metrics))
        width = 0.2
        colors = ["#3498db", "#e67e22", "#e74c3c", "#9b59b6"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # Performance metrics
        for i, (method, color) in enumerate(zip(methods, colors)):
            values = [results[method].get(m, 0) for m in metrics]
            bars = ax1.bar(x + i * width, values, width, label=method,
                           color=color, alpha=0.87, edgecolor="black")
            for bar, v in zip(bars, values):
                ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                         f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax1.set_xlabel("Metric", fontsize=12)
        ax1.set_ylabel("Score", fontsize=12)
        ax1.set_title("Model Comparison — Performance Metrics", fontsize=14, fontweight="bold")
        ax1.set_xticks(x + width * 1.5)
        ax1.set_xticklabels(metric_labels, rotation=10)
        ax1.set_ylim(0, 1.15)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, axis="y")

        # Inference time comparison
        times = [results[m].get("time_ms", 0) for m in methods]
        ax2.barh(methods, times, color=colors, edgecolor="black", alpha=0.87)
        for i, t in enumerate(times):
            ax2.text(t + 0.5, i, f"{t:.1f} ms", va="center", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Inference Time (ms per image)", fontsize=12)
        ax2.set_title("Inference Speed Comparison", fontsize=14, fontweight="bold")
        ax2.grid(True, alpha=0.3, axis="x")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
        plt.show()

    # ---- 6. ROC Curves (all models) ----
    @staticmethod
    def plot_roc_curves(roc_data: Dict, save_path: str = None):
        """
        Plot ROC curves for all methods on same axes.
        
        roc_data format:
        {
            "ELA": {"fpr": [...], "tpr": [...], "auc": 0.83},
            "SIFT": {...},
            ...
        }
        """
        colors = {"ELA": "#3498db", "SIFT": "#e67e22", "CNN": "#e74c3c", "Ensemble": "#9b59b6"}

        fig, ax = plt.subplots(figsize=(9, 8))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")

        for method, data in roc_data.items():
            ax.plot(
                data["fpr"], data["tpr"],
                color=colors.get(method, "gray"),
                lw=2.5,
                label=f"{method} (AUC={data['auc']:.4f})",
            )

        ax.fill_between(
            roc_data.get("Ensemble", {}).get("fpr", [0, 1]),
            roc_data.get("Ensemble", {}).get("tpr", [0, 1]),
            alpha=0.1, color="#9b59b6",
        )

        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
        ax.set_ylabel("True Positive Rate (Sensitivity/Recall)", fontsize=12)
        ax.set_title("ROC Curves — All Detection Methods", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
        plt.show()

    # ---- 7. Confusion Matrices (side by side) ----
    @staticmethod
    def plot_confusion_matrices(cm_data: Dict, save_path: str = None):
        """
        Plot 4 confusion matrices side-by-side.
        
        cm_data format:
        {
            "ELA": np.array([[tn, fp], [fn, tp]]),
            "SIFT": ...,
            "CNN": ...,
            "Ensemble": ...,
        }
        """
        fig, axes = plt.subplots(1, len(cm_data), figsize=(5 * len(cm_data), 5))
        if len(cm_data) == 1:
            axes = [axes]

        labels = ["Authentic", "Forged"]

        for ax, (method, cm) in zip(axes, cm_data.items()):
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                ax=ax, annot_kws={"size": 14},
                linewidths=0.5, linecolor="gray",
            )
            tn, fp, fn, tp = cm.ravel()
            acc = (tp + tn) / (tp + tn + fp + fn)
            ax.set_title(f"{method}\nAccuracy: {acc:.3f}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Predicted", fontsize=11)
            ax.set_ylabel("True", fontsize=11)

        plt.tight_layout()
        plt.suptitle("Confusion Matrices — All Methods", fontsize=15, fontweight="bold", y=1.02)
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
        plt.show()

    # ---- 8. Sample Images Grid ----
    @staticmethod
    def plot_sample_images(image_paths: List[str], labels: List[str],
                           ela_results: List = None, ncols: int = 4, save_path: str = None):
        """Show grid of sample images with labels and optional ELA overlays."""
        n = len(image_paths)
        nrows = (n + ncols - 1) // ncols
        has_ela = ela_results is not None and len(ela_results) == n

        fig, axes = plt.subplots(nrows, ncols * (2 if has_ela else 1),
                                 figsize=(ncols * 4 * (2 if has_ela else 1), nrows * 4))
        axes = np.array(axes).flatten()

        for i, (path, label) in enumerate(zip(image_paths, labels)):
            img = Image.open(path).convert("RGB")
            col_idx = i * 2 if has_ela else i

            axes[col_idx].imshow(img)
            color = "red" if "forged" in label.lower() else "green"
            axes[col_idx].set_title(label, color=color, fontsize=10, fontweight="bold")
            axes[col_idx].axis("off")

            if has_ela:
                ela = ela_results[i]
                axes[col_idx + 1].imshow(ela)
                axes[col_idx + 1].set_title("ELA", fontsize=9, color="gray")
                axes[col_idx + 1].axis("off")

        # Hide unused axes
        for j in range(len(image_paths) * (2 if has_ela else 1), len(axes)):
            axes[j].axis("off")

        plt.suptitle("Sample Dataset Images (with ELA)" if has_ela else "Sample Dataset Images",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight")
        plt.show()


# ------------------------------------------------------------------
# Standalone summary table functions
# ------------------------------------------------------------------
def print_model_comparison_table(results: Dict):
    """Print formatted comparison table."""
    metrics = ["accuracy", "precision", "recall", "f1", "auc", "time_ms", "size_mb"]
    header = f"{'Method':<12}" + "".join(f"{m:>12}" for m in metrics)
    print("\n" + "=" * len(header))
    print("MODEL COMPARISON TABLE")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for method, data in results.items():
        row = f"{method:<12}"
        for m in metrics:
            v = data.get(m, "-")
            if isinstance(v, float):
                row += f"{v:>12.4f}"
            else:
                row += f"{str(v):>12}"
        print(row)

    print("=" * len(header))


# Alias for backwards compatibility with notebook
print_metrics_table = print_model_comparison_table