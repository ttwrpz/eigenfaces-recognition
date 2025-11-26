"""
Comprehensive Experiments for Eigenfaces Project

This script runs all experiments required for the project report.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from pathlib import Path

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import ORLDatasetLoader, stratified_split, FacePreprocessor
from eigenfaces import Eigenfaces, CrossValidator
from recognition import FaceRecognitionSystem
from evaluation import FaceRecognitionEvaluator, plot_confusion_matrix
from visualization import plot_accuracy_vs_components, save_figure


class ExperimentRunner:
    """Runs comprehensive experiments for eigenfaces project."""

    def __init__(self, data_path: str, output_dir: str = "../results"):
        """
        Initialize experiment runner.

        Args:
            data_path: Path to ORL dataset
            output_dir: Directory to save results
        """
        self.data_path = data_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.figures_dir = self.output_dir / "figures" / "experiments"
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_dir = self.output_dir / "metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        print("Loading dataset...")
        loader = ORLDatasetLoader(data_path)
        self.images, self.labels, self.paths = loader.load_dataset()
        print(f"Loaded {len(self.images)} images from {len(np.unique(self.labels))} subjects\n")

    def experiment_1_optimal_components(self):
        """
        Experiment 1: Find optimal number of components.

        Tests different numbers of components and evaluates accuracy.
        """
        print("=" * 70)
        print("EXPERIMENT 1: Optimal Number of Components")
        print("=" * 70)
        print()

        # Component values to test
        n_components_list = [1, 5, 10, 20, 30, 40, 50, 75, 100, 150]

        # Use 5-fold cross-validation
        cv = CrossValidator(n_splits=5, random_state=42)

        results = []

        for n_comp in n_components_list:
            print(f"Testing {n_comp} components...")

            model = Eigenfaces(n_components=n_comp)
            scores = cv.cross_val_score(model, self.images, self.labels)

            mean_score = np.mean(scores)
            std_score = np.std(scores)

            results.append({
                'n_components': n_comp,
                'mean_accuracy': mean_score,
                'std_accuracy': std_score
            })

            print(f"  Accuracy: {mean_score:.4f} ± {std_score:.4f}")

        # Save results
        df = pd.DataFrame(results)
        df.to_csv(self.metrics_dir / "experiment1_optimal_components.csv", index=False)

        # Plot
        fig = plot_accuracy_vs_components(
            df['n_components'].tolist(),
            df['mean_accuracy'].tolist(),
            df['std_accuracy'].tolist(),
            title="Accuracy vs Number of Components (5-Fold CV)"
        )
        save_figure(fig, self.figures_dir / "exp1_accuracy_vs_components.png")

        print(f"\nBest performance: {df.loc[df['mean_accuracy'].idxmax()]}")
        print()

        return df

    def experiment_2_noise_robustness(self):
        """
        Experiment 2: Test robustness to noise.

        Evaluates performance degradation with different noise levels.
        """
        print("=" * 70)
        print("EXPERIMENT 2: Noise Robustness")
        print("=" * 70)
        print()

        # Noise levels to test (standard deviation)
        noise_levels = [0, 0.01, 0.05, 0.1, 0.2, 0.3]

        # Use fixed train/test split
        X_train, X_test, y_train, y_test = stratified_split(
            self.images, self.labels, n_train_per_class=8, random_state=42
        )

        # Train model on clean data
        n_components = 50
        recognition_system = FaceRecognitionSystem(n_components=n_components)
        recognition_system.train(X_train, y_train)

        preprocessor = FacePreprocessor()
        results = []

        for noise_level in noise_levels:
            print(f"Testing noise level: {noise_level}")

            # Add noise to test set
            if noise_level == 0:
                X_test_noisy = X_test
            else:
                X_test_noisy = X_test + np.random.normal(0, noise_level, X_test.shape)
                X_test_noisy = np.clip(X_test_noisy, 0, 1)

            # Evaluate
            predictions, distances, confidences = recognition_system.recognize(X_test_noisy)

            evaluator = FaceRecognitionEvaluator()
            metrics = evaluator.evaluate(y_test, predictions, distances)

            results.append({
                'noise_level': noise_level,
                'accuracy': metrics['accuracy'],
                'precision': metrics['precision_macro'],
                'recall': metrics['recall_macro'],
                'f1_score': metrics['f1_macro']
            })

            print(f"  Accuracy: {metrics['accuracy']:.4f}")

        # Save results
        df = pd.DataFrame(results)
        df.to_csv(self.metrics_dir / "experiment2_noise_robustness.csv", index=False)

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df['noise_level'], df['accuracy'], 'b-o', linewidth=2, markersize=8,
               label='Accuracy')
        ax.plot(df['noise_level'], df['precision'], 'r--s', linewidth=2, markersize=6,
               label='Precision')
        ax.plot(df['noise_level'], df['recall'], 'g--^', linewidth=2, markersize=6,
               label='Recall')
        ax.set_xlabel('Noise Level (σ)', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Performance vs Noise Level', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_ylim([0, 1.05])

        save_figure(fig, self.figures_dir / "exp2_noise_robustness.png")

        print()
        return df

    def experiment_3_training_size_impact(self):
        """
        Experiment 3: Impact of training set size.

        Tests how accuracy varies with different amounts of training data.
        """
        print("=" * 70)
        print("EXPERIMENT 3: Training Size Impact")
        print("=" * 70)
        print()

        # Training sizes to test (percentage of data)
        train_percentages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

        n_components = 50
        n_runs = 5  # Multiple runs for stability

        results = []

        for train_pct in train_percentages:
            print(f"Testing with {train_pct*100:.0f}% training data...")

            accuracies = []

            for run in range(n_runs):
                # Split data
                n_train = int(len(self.images) * train_pct)
                indices = np.random.permutation(len(self.images))
                train_indices = indices[:n_train]
                test_indices = indices[n_train:]

                X_train = self.images[train_indices]
                y_train = self.labels[train_indices]
                X_test = self.images[test_indices]
                y_test = self.labels[test_indices]

                # Train and evaluate
                model = Eigenfaces(n_components=n_components)
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                accuracy = np.mean(y_pred == y_test)
                accuracies.append(accuracy)

            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)

            results.append({
                'train_percentage': train_pct,
                'mean_accuracy': mean_acc,
                'std_accuracy': std_acc,
                'n_train_samples': int(len(self.images) * train_pct)
            })

            print(f"  Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

        # Save results
        df = pd.DataFrame(results)
        df.to_csv(self.metrics_dir / "experiment3_training_size.csv", index=False)

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df['train_percentage'] * 100, df['mean_accuracy'], 'b-o',
               linewidth=2, markersize=8)
        ax.fill_between(
            df['train_percentage'] * 100,
            df['mean_accuracy'] - df['std_accuracy'],
            df['mean_accuracy'] + df['std_accuracy'],
            alpha=0.3
        )
        ax.set_xlabel('Training Data (%)', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Learning Curve: Accuracy vs Training Size', fontsize=14,
                    fontweight='bold')
        ax.grid(alpha=0.3)
        ax.set_ylim([0, 1.05])

        save_figure(fig, self.figures_dir / "exp3_training_size_impact.png")

        print()
        return df

    def experiment_4_computation_time(self):
        """
        Experiment 4: Computational performance analysis.

        Measures training time and prediction speed.
        """
        print("=" * 70)
        print("EXPERIMENT 4: Computation Time Analysis")
        print("=" * 70)
        print()

        # Component values to test
        n_components_list = [10, 20, 30, 40, 50, 75, 100, 150]

        # Use fixed split
        X_train, X_test, y_train, y_test = stratified_split(
            self.images, self.labels, n_train_per_class=8, random_state=42
        )

        results = []

        for n_comp in n_components_list:
            print(f"Testing {n_comp} components...")

            # Measure training time
            model = Eigenfaces(n_components=n_comp)

            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time

            # Measure prediction time
            start_time = time.time()
            predictions = model.predict(X_test)
            prediction_time = time.time() - start_time
            time_per_image = prediction_time / len(X_test) * 1000  # milliseconds

            # Calculate accuracy
            accuracy = np.mean(predictions == y_test)

            results.append({
                'n_components': n_comp,
                'training_time': training_time,
                'prediction_time': prediction_time,
                'time_per_image_ms': time_per_image,
                'accuracy': accuracy
            })

            print(f"  Training: {training_time:.3f}s, Prediction: {time_per_image:.2f}ms/image")

        # Save results
        df = pd.DataFrame(results)
        df.to_csv(self.metrics_dir / "experiment4_computation_time.csv", index=False)

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Training time vs components
        ax1.plot(df['n_components'], df['training_time'], 'b-o', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Components', fontsize=12)
        ax1.set_ylabel('Training Time (seconds)', fontsize=12)
        ax1.set_title('Training Time vs Components', fontsize=12, fontweight='bold')
        ax1.grid(alpha=0.3)

        # Prediction time vs components
        ax2.plot(df['n_components'], df['time_per_image_ms'], 'r-s', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Components', fontsize=12)
        ax2.set_ylabel('Time per Image (ms)', fontsize=12)
        ax2.set_title('Prediction Speed vs Components', fontsize=12, fontweight='bold')
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        save_figure(fig, self.figures_dir / "exp4_computation_time.png")

        print()
        return df

    def experiment_5_distance_threshold(self):
        """
        Experiment 5: Distance threshold optimization.

        Analyzes distance distributions and finds optimal threshold.
        """
        print("=" * 70)
        print("EXPERIMENT 5: Distance Threshold Analysis")
        print("=" * 70)
        print()

        # Use fixed split
        X_train, X_test, y_train, y_test = stratified_split(
            self.images, self.labels, n_train_per_class=8, random_state=42
        )

        # Train model
        n_components = 50
        recognition_system = FaceRecognitionSystem(n_components=n_components)
        recognition_system.train(X_train, y_train)

        # Get predictions with distances
        predictions, distances, confidences = recognition_system.recognize(X_test)

        # Separate correct and incorrect predictions
        correct_mask = predictions == y_test
        distances_correct = distances[correct_mask]
        distances_incorrect = distances[~correct_mask]

        print(f"Correct predictions: {np.sum(correct_mask)}")
        print(f"Incorrect predictions: {np.sum(~correct_mask)}")
        print(f"Mean distance (correct): {np.mean(distances_correct):.4f}")
        print(f"Mean distance (incorrect): {np.mean(distances_incorrect):.4f}")
        print(f"Current threshold: {recognition_system.distance_threshold:.4f}")

        # Test different thresholds
        thresholds = np.linspace(np.min(distances), np.max(distances), 100)
        accuracies = []

        for threshold in thresholds:
            # Simulate predictions with this threshold
            temp_predictions = np.where(distances > threshold, -1, predictions)

            # Calculate accuracy (excluding unknowns)
            known_mask = temp_predictions != -1
            if np.sum(known_mask) > 0:
                accuracy = np.mean(y_test[known_mask] == temp_predictions[known_mask])
            else:
                accuracy = 0

            accuracies.append(accuracy)

        optimal_threshold = thresholds[np.argmax(accuracies)]

        print(f"Optimal threshold: {optimal_threshold:.4f}")
        print(f"Max accuracy: {np.max(accuracies):.4f}")

        # Save results
        results = {
            'current_threshold': recognition_system.distance_threshold,
            'optimal_threshold': optimal_threshold,
            'mean_distance_correct': np.mean(distances_correct),
            'mean_distance_incorrect': np.mean(distances_incorrect),
            'std_distance_correct': np.std(distances_correct),
            'std_distance_incorrect': np.std(distances_incorrect)
        }

        pd.DataFrame([results]).to_csv(
            self.metrics_dir / "experiment5_threshold_analysis.csv", index=False
        )

        # Plot distance distributions
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Distance histogram
        ax1.hist(distances_correct, bins=30, alpha=0.6, label='Correct', color='green')
        ax1.hist(distances_incorrect, bins=30, alpha=0.6, label='Incorrect', color='red')
        ax1.axvline(recognition_system.distance_threshold, color='blue', linestyle='--',
                   linewidth=2, label='Auto Threshold')
        ax1.axvline(optimal_threshold, color='purple', linestyle='--', linewidth=2,
                   label='Optimal Threshold')
        ax1.set_xlabel('Distance', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distance Distribution', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Accuracy vs threshold
        ax2.plot(thresholds, accuracies, 'b-', linewidth=2)
        ax2.axvline(optimal_threshold, color='red', linestyle='--', linewidth=2,
                   label=f'Optimal: {optimal_threshold:.3f}')
        ax2.set_xlabel('Threshold', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Accuracy vs Threshold', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()
        save_figure(fig, self.figures_dir / "exp5_threshold_analysis.png")

        print()
        return results

    def run_all_experiments(self):
        """Run all experiments."""
        print("\n" + "=" * 70)
        print("RUNNING ALL EXPERIMENTS")
        print("=" * 70)
        print()

        start_time = time.time()

        exp1_results = self.experiment_1_optimal_components()
        exp2_results = self.experiment_2_noise_robustness()
        exp3_results = self.experiment_3_training_size_impact()
        exp4_results = self.experiment_4_computation_time()
        exp5_results = self.experiment_5_distance_threshold()

        total_time = time.time() - start_time

        print("=" * 70)
        print("ALL EXPERIMENTS COMPLETED!")
        print("=" * 70)
        print(f"\nTotal time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"\nResults saved to: {self.output_dir}")
        print(f"Figures saved to: {self.figures_dir}")
        print(f"Metrics saved to: {self.metrics_dir}")
        print()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Run eigenfaces experiments")
    parser.add_argument(
        '--data',
        type=str,
        default='../data/raw/orl_faces',
        help='Path to ORL dataset'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='../results',
        help='Output directory'
    )
    parser.add_argument(
        '--experiment',
        type=int,
        choices=[1, 2, 3, 4, 5],
        help='Run specific experiment (1-5), or all if not specified'
    )

    args = parser.parse_args()

    runner = ExperimentRunner(args.data, args.output)

    if args.experiment is None:
        runner.run_all_experiments()
    elif args.experiment == 1:
        runner.experiment_1_optimal_components()
    elif args.experiment == 2:
        runner.experiment_2_noise_robustness()
    elif args.experiment == 3:
        runner.experiment_3_training_size_impact()
    elif args.experiment == 4:
        runner.experiment_4_computation_time()
    elif args.experiment == 5:
        runner.experiment_5_distance_threshold()


if __name__ == "__main__":
    main()
