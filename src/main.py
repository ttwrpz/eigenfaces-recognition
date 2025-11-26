"""
Main Entry Point for Eigenfaces Face Recognition System

This script provides a command-line interface for training and testing
the eigenfaces recognition system.
"""

import argparse
import os
import numpy as np
from typing import Optional

from preprocessing import ORLDatasetLoader, stratified_split
from eigenfaces import Eigenfaces
from recognition import FaceRecognitionSystem
from evaluation import FaceRecognitionEvaluator, plot_confusion_matrix
from visualization import EigenfaceVisualizer, save_figure, plot_accuracy_vs_components


def train_and_evaluate(
    data_path: str,
    n_components: int = 50,
    n_train_per_class: int = 8,
    output_dir: str = "results",
    random_state: int = 42
):
    """
    Train eigenfaces model and evaluate performance.

    Args:
        data_path: Path to ORL dataset
        n_components: Number of principal components
        n_train_per_class: Training samples per class
        output_dir: Directory for saving results
        random_state: Random seed
    """
    print("=" * 70)
    print("EIGENFACES FACE RECOGNITION SYSTEM")
    print("=" * 70)
    print()

    # Load dataset
    print("Loading ORL dataset...")
    loader = ORLDatasetLoader(data_path)
    images, labels, paths = loader.load_dataset()

    print(f"Loaded {len(images)} images")
    print(f"Image dimensions: {images.shape[1]} features")
    print(f"Number of subjects: {len(np.unique(labels))}")
    print()

    # Split data
    print(f"Splitting data ({n_train_per_class} training samples per class)...")
    X_train, X_test, y_train, y_test = stratified_split(
        images, labels, n_train_per_class=n_train_per_class, random_state=random_state
    )

    print(f"Training set: {X_train.shape[0]} images")
    print(f"Test set: {X_test.shape[0]} images")
    print()

    # Train model
    print(f"Training eigenfaces model with {n_components} components...")
    recognition_system = FaceRecognitionSystem(n_components=n_components, k_neighbors=1)
    recognition_system.train(X_train, y_train)

    info = recognition_system.get_model_info()
    print(f"Training completed!")
    print(f"Variance explained: {info['variance_explained']:.4f} ({info['variance_explained']*100:.2f}%)")
    print(f"Distance threshold: {info['distance_threshold']:.4f}")
    print()

    # Evaluate on test set
    print("Evaluating on test set...")
    predictions, distances, confidences = recognition_system.recognize(X_test)

    evaluator = FaceRecognitionEvaluator()
    metrics = evaluator.evaluate(y_test, predictions, distances)
    evaluator.print_metrics()

    # Compute confusion matrix
    cm = evaluator.compute_confusion_matrix(y_test, predictions)

    # Per-class accuracy
    per_class_acc = evaluator.per_class_accuracy(y_test, predictions)

    print("\nPer-class accuracy (top 10 classes):")
    for i, (cls, acc) in enumerate(sorted(per_class_acc.items())[:10]):
        print(f"  Subject {cls+1}: {acc:.4f}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # Visualizations
    print("\nGenerating visualizations...")
    visualizer = EigenfaceVisualizer()

    # 1. Eigenfaces
    print("  - Eigenfaces grid")
    fig1 = visualizer.plot_eigenfaces(
        recognition_system.model.eigenfaces,
        n_display=16,
        title="Top 16 Eigenfaces"
    )
    save_figure(fig1, os.path.join(figures_dir, "eigenfaces.png"))

    # 2. Mean face
    print("  - Mean face")
    fig2 = visualizer.plot_mean_face(recognition_system.model.mean_face)
    save_figure(fig2, os.path.join(figures_dir, "mean_face.png"))

    # 3. Variance explained
    print("  - Variance explained")
    variance_ratios = recognition_system.model.get_variance_explained()
    fig3 = visualizer.plot_variance_explained(variance_ratios)
    save_figure(fig3, os.path.join(figures_dir, "variance_explained.png"))

    # 4. Confusion matrix
    if len(cm) > 0:
        print("  - Confusion matrix")
        fig4 = plot_confusion_matrix(cm, title="Confusion Matrix (Test Set)")
        save_figure(fig4, os.path.join(figures_dir, "confusion_matrix.png"))

    # 5. Sample reconstruction
    print("  - Face reconstruction")
    sample_idx = 0
    original = X_test[sample_idx]
    reconstructed = recognition_system.model.reconstruct(original.reshape(1, -1))[0]
    fig5 = visualizer.plot_reconstruction_comparison(
        original, reconstructed, n_components
    )
    save_figure(fig5, os.path.join(figures_dir, "reconstruction.png"))

    # Save model
    model_path = os.path.join(output_dir, "models", "eigenfaces_model.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    recognition_system.save(model_path)

    print(f"\nResults saved to {output_dir}/")
    print("Done!")


def recognize_image(
    image_path: str,
    model_path: str
):
    """
    Recognize a single face image.

    Args:
        image_path: Path to image file
        model_path: Path to saved model
    """
    print("Loading model...")
    recognition_system = FaceRecognitionSystem()
    recognition_system.load(model_path)

    print(f"Recognizing face from {image_path}...")
    label, name, distance, confidence = recognition_system.recognize_from_path(image_path)

    print("\n" + "=" * 50)
    print("RECOGNITION RESULT")
    print("=" * 50)
    print(f"Predicted: {name}")
    print(f"Label: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Distance: {distance:.4f}")
    print(f"Threshold: {recognition_system.distance_threshold:.4f}")

    if label == -1:
        print("Status: UNKNOWN FACE")
    else:
        print("Status: RECOGNIZED")

    print("=" * 50)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Eigenfaces Face Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train and evaluate:
    python main.py --data data/raw/orl_faces --train --components 50

  Recognize single image:
    python main.py --recognize image.pgm --model results/models/eigenfaces_model.pkl

  Launch GUI:
    python gui_demo.py
        """
    )

    parser.add_argument(
        '--data',
        type=str,
        default='./data/raw/orl_faces',
        help='Path to ORL dataset directory'
    )

    parser.add_argument(
        '--train',
        action='store_true',
        help='Train and evaluate model'
    )

    parser.add_argument(
        '--components',
        type=int,
        default=50,
        help='Number of principal components (default: 50)'
    )

    parser.add_argument(
        '--train-per-class',
        type=int,
        default=8,
        help='Training samples per class (default: 8)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='../results',
        help='Output directory for results (default: ../results)'
    )

    parser.add_argument(
        '--recognize',
        type=str,
        help='Path to image file to recognize'
    )

    parser.add_argument(
        '--model',
        type=str,
        default='../results/models/eigenfaces_model.pkl',
        help='Path to saved model file'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )

    args = parser.parse_args()

    if args.train:
        train_and_evaluate(
            data_path=args.data,
            n_components=args.components,
            n_train_per_class=args.train_per_class,
            output_dir=args.output,
            random_state=args.seed
        )
    elif args.recognize:
        recognize_image(args.recognize, args.model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
