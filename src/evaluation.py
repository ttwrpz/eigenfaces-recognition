"""
Evaluation Metrics Module

This module provides comprehensive evaluation metrics for face recognition.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix as sklearn_confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


class FaceRecognitionEvaluator:
    """Comprehensive evaluation metrics for face recognition."""

    def __init__(self):
        """Initialize evaluator."""
        self.results = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        distances: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            distances: Optional distance values

        Returns:
            Dictionary of metrics
        """
        # Filter out unknown predictions (-1) for standard metrics
        known_mask = y_pred != -1
        y_true_known = y_true[known_mask]
        y_pred_known = y_pred[known_mask]

        metrics = {}

        # Basic metrics
        if len(y_pred_known) > 0:
            metrics['accuracy'] = accuracy_score(y_true_known, y_pred_known)
            metrics['precision_macro'] = precision_score(
                y_true_known, y_pred_known, average='macro', zero_division=0
            )
            metrics['recall_macro'] = recall_score(
                y_true_known, y_pred_known, average='macro', zero_division=0
            )
            metrics['f1_macro'] = f1_score(
                y_true_known, y_pred_known, average='macro', zero_division=0
            )

            # Weighted metrics
            metrics['precision_weighted'] = precision_score(
                y_true_known, y_pred_known, average='weighted', zero_division=0
            )
            metrics['recall_weighted'] = recall_score(
                y_true_known, y_pred_known, average='weighted', zero_division=0
            )
            metrics['f1_weighted'] = f1_score(
                y_true_known, y_pred_known, average='weighted', zero_division=0
            )
        else:
            # All predictions are unknown
            metrics['accuracy'] = 0.0
            metrics['precision_macro'] = 0.0
            metrics['recall_macro'] = 0.0
            metrics['f1_macro'] = 0.0
            metrics['precision_weighted'] = 0.0
            metrics['recall_weighted'] = 0.0
            metrics['f1_weighted'] = 0.0

        # Unknown detection metrics
        n_unknown_pred = np.sum(y_pred == -1)
        metrics['unknown_rate'] = n_unknown_pred / len(y_pred)
        metrics['known_rate'] = 1 - metrics['unknown_rate']

        # Distance statistics (if provided)
        if distances is not None:
            metrics['mean_distance'] = np.mean(distances)
            metrics['std_distance'] = np.std(distances)
            metrics['min_distance'] = np.min(distances)
            metrics['max_distance'] = np.max(distances)
            metrics['median_distance'] = np.median(distances)

        self.results = metrics
        return metrics

    def compute_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> np.ndarray:
        """
        Compute confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Confusion matrix
        """
        # Filter unknown predictions
        known_mask = y_pred != -1
        y_true_known = y_true[known_mask]
        y_pred_known = y_pred[known_mask]

        if len(y_pred_known) == 0:
            return np.array([[]])

        return sklearn_confusion_matrix(y_true_known, y_pred_known)

    def per_class_accuracy(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[int, float]:
        """
        Compute per-class accuracy.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary mapping class to accuracy
        """
        # Filter unknown predictions
        known_mask = y_pred != -1
        y_true_known = y_true[known_mask]
        y_pred_known = y_pred[known_mask]

        per_class_acc = {}

        for label in np.unique(y_true_known):
            class_mask = y_true_known == label
            class_true = y_true_known[class_mask]
            class_pred = y_pred_known[class_mask]

            accuracy = np.mean(class_true == class_pred)
            per_class_acc[label] = accuracy

        return per_class_acc

    def compute_roc_data(
        self,
        y_true: np.ndarray,
        distances: np.ndarray,
        thresholds: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute data for ROC-like curve for unknown detection.

        Args:
            y_true: True labels
            distances: Distance values
            thresholds: Optional threshold values to test

        Returns:
            Tuple of (thresholds, true_positive_rates, false_positive_rates)
        """
        if thresholds is None:
            thresholds = np.linspace(
                np.min(distances), np.max(distances), 100
            )

        tpr_list = []
        fpr_list = []

        for threshold in thresholds:
            # Predict unknown if distance > threshold
            y_pred = np.where(distances > threshold, -1, y_true)

            # For this context, "positive" means correctly identified as known
            # True positive: correctly identified as known
            tp = np.sum((y_pred != -1) & (y_pred == y_true))
            # False positive: incorrectly identified as known
            fp = np.sum((y_pred != -1) & (y_pred != y_true))
            # True negative: correctly rejected (unknown)
            # False negative: incorrectly rejected (should be known)
            fn = np.sum((y_pred == -1) & (distances <= threshold))

            # True positive rate
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            # False positive rate
            fpr = fp / (fp + tp) if (fp + tp) > 0 else 0

            tpr_list.append(tpr)
            fpr_list.append(fpr)

        return thresholds, np.array(tpr_list), np.array(fpr_list)

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        distances: np.ndarray,
        thresholds: Optional[np.ndarray] = None
    ) -> float:
        """
        Find optimal threshold that maximizes accuracy.

        Args:
            y_true: True labels
            distances: Distance values
            thresholds: Optional threshold values to test

        Returns:
            Optimal threshold value
        """
        if thresholds is None:
            thresholds = np.linspace(
                np.min(distances), np.max(distances), 100
            )

        best_threshold = thresholds[0]
        best_accuracy = 0

        for threshold in thresholds:
            # Simulate predictions with this threshold
            y_pred = np.where(distances > threshold, -1, y_true)

            # Compute accuracy (excluding unknowns)
            known_mask = y_pred != -1
            if np.sum(known_mask) > 0:
                accuracy = np.mean(y_true[known_mask] == y_pred[known_mask])

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_threshold = threshold

        return best_threshold

    def print_metrics(self, metrics: Optional[Dict[str, float]] = None):
        """
        Print formatted metrics.

        Args:
            metrics: Metrics dictionary (uses self.results if None)
        """
        if metrics is None:
            metrics = self.results

        print("\n" + "=" * 60)
        print("FACE RECOGNITION EVALUATION METRICS")
        print("=" * 60)

        print("\nClassification Metrics:")
        print(f"  Accuracy:          {metrics.get('accuracy', 0):.4f}")
        print(f"  Precision (macro): {metrics.get('precision_macro', 0):.4f}")
        print(f"  Recall (macro):    {metrics.get('recall_macro', 0):.4f}")
        print(f"  F1 Score (macro):  {metrics.get('f1_macro', 0):.4f}")

        print("\nUnknown Detection:")
        print(f"  Known rate:        {metrics.get('known_rate', 0):.4f}")
        print(f"  Unknown rate:      {metrics.get('unknown_rate', 0):.4f}")

        if 'mean_distance' in metrics:
            print("\nDistance Statistics:")
            print(f"  Mean:              {metrics.get('mean_distance', 0):.4f}")
            print(f"  Std Dev:           {metrics.get('std_distance', 0):.4f}")
            print(f"  Min:               {metrics.get('min_distance', 0):.4f}")
            print(f"  Max:               {metrics.get('max_distance', 0):.4f}")
            print(f"  Median:            {metrics.get('median_distance', 0):.4f}")

        print("=" * 60 + "\n")


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: Optional[list] = None,
    title: str = "Confusion Matrix",
    cmap: str = "Blues",
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot confusion matrix heatmap.

    Args:
        confusion_matrix: Confusion matrix array
        class_names: Optional class labels
        title: Plot title
        cmap: Colormap name
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt='d',
        cmap=cmap,
        square=True,
        cbar_kws={'label': 'Count'},
        ax=ax
    )

    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    if class_names is not None:
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names, rotation=0)

    plt.tight_layout()
    return fig


def plot_per_class_accuracy(
    per_class_acc: Dict[int, float],
    title: str = "Per-Class Accuracy",
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot per-class accuracy bar chart.

    Args:
        per_class_acc: Dictionary of class to accuracy
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    classes = sorted(per_class_acc.keys())
    accuracies = [per_class_acc[c] for c in classes]

    bars = ax.bar(classes, accuracies, color='skyblue', edgecolor='navy')

    # Color bars based on accuracy
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        if acc >= 0.9:
            bar.set_color('green')
        elif acc >= 0.7:
            bar.set_color('orange')
        else:
            bar.set_color('red')

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.05])
    ax.axhline(y=np.mean(accuracies), color='red', linestyle='--',
               label=f'Mean: {np.mean(accuracies):.3f}')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    return fig


def plot_distance_distribution(
    distances_correct: np.ndarray,
    distances_incorrect: np.ndarray,
    threshold: Optional[float] = None,
    title: str = "Distance Distribution",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot distribution of distances for correct and incorrect predictions.

    Args:
        distances_correct: Distances for correct predictions
        distances_incorrect: Distances for incorrect predictions
        threshold: Optional threshold line to display
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Plot histograms
    ax.hist(distances_correct, bins=30, alpha=0.6, label='Correct', color='green')
    ax.hist(distances_incorrect, bins=30, alpha=0.6, label='Incorrect', color='red')

    if threshold is not None:
        ax.axvline(x=threshold, color='blue', linestyle='--', linewidth=2,
                   label=f'Threshold: {threshold:.3f}')

    ax.set_xlabel('Distance', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    print("Evaluation Module - Example Usage")
    print("=" * 50)

    # Generate synthetic data for demonstration
    np.random.seed(42)
    n_samples = 100
    n_classes = 10

    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = y_true.copy()

    # Introduce some errors
    error_indices = np.random.choice(n_samples, size=20, replace=False)
    y_pred[error_indices] = np.random.randint(0, n_classes, 20)

    # Add some unknown predictions
    unknown_indices = np.random.choice(n_samples, size=10, replace=False)
    y_pred[unknown_indices] = -1

    # Generate distances
    distances = np.random.rand(n_samples) * 2

    # Evaluate
    evaluator = FaceRecognitionEvaluator()
    metrics = evaluator.evaluate(y_true, y_pred, distances)
    evaluator.print_metrics()

    # Per-class accuracy
    per_class_acc = evaluator.per_class_accuracy(y_true, y_pred)
    print("\nPer-class accuracy:")
    for cls, acc in per_class_acc.items():
        print(f"  Class {cls}: {acc:.4f}")
