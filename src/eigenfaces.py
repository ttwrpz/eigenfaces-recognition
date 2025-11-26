"""
Eigenfaces Algorithm Implementation

This module implements the core PCA-based eigenfaces algorithm for face recognition.
"""

import numpy as np
from typing import Optional, Tuple
import pickle
import os


class Eigenfaces:
    """
    Eigenfaces algorithm using PCA for face recognition.

    This class implements the complete eigenfaces pipeline including:
    - Mean face computation
    - Covariance matrix calculation
    - Eigenvalue/eigenvector decomposition
    - Face projection to eigenspace
    - Face reconstruction
    - Distance-based recognition
    """

    def __init__(self, n_components: int = 50):
        """
        Initialize Eigenfaces model.

        Args:
            n_components: Number of principal components (eigenfaces) to keep
        """
        self.n_components = n_components
        self.mean_face = None
        self.eigenfaces = None
        self.eigenvalues = None
        self.training_faces = None
        self.training_labels = None
        self.projected_training = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Eigenfaces':
        """
        Train the eigenfaces model on face data.

        Args:
            X: Training images (n_samples, n_features)
            y: Training labels (n_samples,)

        Returns:
            self
        """
        n_samples, n_features = X.shape

        # Store training data
        self.training_faces = X.copy()
        self.training_labels = y.copy()

        # Step 1: Compute mean face
        self.mean_face = np.mean(X, axis=0)

        # Step 2: Center the data (subtract mean face)
        X_centered = X - self.mean_face

        # Step 3: Compute covariance matrix
        # Use the trick: C = A^T A instead of A A^T for efficiency
        # when n_features > n_samples
        if n_samples < n_features:
            # Compute L = X_centered @ X_centered.T (n_samples x n_samples)
            L = (X_centered @ X_centered.T) / n_samples

            # Compute eigenvalues and eigenvectors of L
            eigenvalues, eigenvectors = np.linalg.eigh(L)

            # Sort by eigenvalues in descending order
            idx = eigenvalues.argsort()[::-1]
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]

            # Convert to eigenfaces: X_centered.T @ eigenvectors
            eigenfaces = X_centered.T @ eigenvectors

            # Normalize eigenfaces
            for i in range(eigenfaces.shape[1]):
                eigenfaces[:, i] = eigenfaces[:, i] / np.linalg.norm(eigenfaces[:, i])

        else:
            # Directly compute covariance matrix
            C = (X_centered.T @ X_centered) / n_samples

            # Compute eigenvalues and eigenvectors
            eigenvalues, eigenfaces = np.linalg.eigh(C)

            # Sort by eigenvalues in descending order
            idx = eigenvalues.argsort()[::-1]
            eigenvalues = eigenvalues[idx]
            eigenfaces = eigenfaces[:, idx]

        # Step 4: Select top k components
        self.eigenvalues = eigenvalues[:self.n_components]
        self.eigenfaces = eigenfaces[:, :self.n_components]

        # Step 5: Project training faces to eigenspace
        self.projected_training = self.project(X)

        return self

    def project(self, X: np.ndarray) -> np.ndarray:
        """
        Project faces to eigenspace.

        Args:
            X: Input images (n_samples, n_features)

        Returns:
            Projected images in eigenspace (n_samples, n_components)
        """
        # Center the data
        X_centered = X - self.mean_face

        # Project onto eigenfaces
        projections = X_centered @ self.eigenfaces

        return projections

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct faces from eigenspace representation.

        Args:
            X: Input images (n_samples, n_features)

        Returns:
            Reconstructed images (n_samples, n_features)
        """
        # Project to eigenspace
        projections = self.project(X)

        # Reconstruct: mean + eigenfaces @ projections
        reconstructed = self.mean_face + projections @ self.eigenfaces.T

        return reconstructed

    def predict(self, X: np.ndarray, k: int = 1) -> np.ndarray:
        """
        Predict labels for input faces using k-NN in eigenspace.

        Args:
            X: Input images to classify (n_samples, n_features)
            k: Number of nearest neighbors to consider

        Returns:
            Predicted labels (n_samples,)
        """
        # Project query faces to eigenspace
        query_projections = self.project(X)

        predictions = []

        for query in query_projections:
            # Compute distances to all training faces in eigenspace
            distances = np.linalg.norm(self.projected_training - query, axis=1)

            # Find k nearest neighbors
            k_nearest_indices = np.argsort(distances)[:k]

            # Get labels of k nearest neighbors
            k_nearest_labels = self.training_labels[k_nearest_indices]

            # Majority vote (for k > 1)
            if k == 1:
                predicted_label = k_nearest_labels[0]
            else:
                # Count occurrences and pick most common
                unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
                predicted_label = unique_labels[np.argmax(counts)]

            predictions.append(predicted_label)

        return np.array(predictions)

    def predict_with_distance(
        self, X: np.ndarray, k: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict labels and return minimum distances.

        Args:
            X: Input images to classify (n_samples, n_features)
            k: Number of nearest neighbors to consider

        Returns:
            Tuple of (predictions, min_distances)
        """
        query_projections = self.project(X)

        predictions = []
        min_distances = []

        for query in query_projections:
            # Compute distances to all training faces
            distances = np.linalg.norm(self.projected_training - query, axis=1)

            # Store minimum distance
            min_distances.append(np.min(distances))

            # Find k nearest neighbors
            k_nearest_indices = np.argsort(distances)[:k]
            k_nearest_labels = self.training_labels[k_nearest_indices]

            # Majority vote
            if k == 1:
                predicted_label = k_nearest_labels[0]
            else:
                unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
                predicted_label = unique_labels[np.argmax(counts)]

            predictions.append(predicted_label)

        return np.array(predictions), np.array(min_distances)

    def get_variance_explained(self) -> np.ndarray:
        """
        Get variance explained by each principal component.

        Returns:
            Array of variance ratios
        """
        total_variance = np.sum(self.eigenvalues)
        variance_explained = self.eigenvalues / total_variance
        return variance_explained

    def get_cumulative_variance(self) -> np.ndarray:
        """
        Get cumulative variance explained.

        Returns:
            Array of cumulative variance ratios
        """
        variance_explained = self.get_variance_explained()
        return np.cumsum(variance_explained)

    def save(self, filepath: str):
        """
        Save the trained model to disk.

        Args:
            filepath: Path to save the model
        """
        model_data = {
            'n_components': self.n_components,
            'mean_face': self.mean_face,
            'eigenfaces': self.eigenfaces,
            'eigenvalues': self.eigenvalues,
            'training_faces': self.training_faces,
            'training_labels': self.training_labels,
            'projected_training': self.projected_training
        }

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")

    def load(self, filepath: str):
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.n_components = model_data['n_components']
        self.mean_face = model_data['mean_face']
        self.eigenfaces = model_data['eigenfaces']
        self.eigenvalues = model_data['eigenvalues']
        self.training_faces = model_data['training_faces']
        self.training_labels = model_data['training_labels']
        self.projected_training = model_data['projected_training']

        print(f"Model loaded from {filepath}")

    def get_eigenface_images(self) -> np.ndarray:
        """
        Get eigenface images for visualization.

        Returns:
            Eigenfaces as image arrays (n_components, n_features)
        """
        return self.eigenfaces.T

    def get_mean_face_image(self) -> np.ndarray:
        """
        Get mean face for visualization.

        Returns:
            Mean face as image array
        """
        return self.mean_face


class CrossValidator:
    """K-fold cross-validation for eigenfaces."""

    def __init__(self, n_splits: int = 5, random_state: Optional[int] = None):
        """
        Initialize cross-validator.

        Args:
            n_splits: Number of folds
            random_state: Random seed
        """
        self.n_splits = n_splits
        self.random_state = random_state

    def split(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate train/test splits.

        Args:
            X: Data array
            y: Labels array

        Yields:
            Tuple of (train_indices, test_indices)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)

        n_samples = len(X)
        indices = np.random.permutation(n_samples)

        fold_size = n_samples // self.n_splits

        for fold in range(self.n_splits):
            test_start = fold * fold_size
            test_end = (fold + 1) * fold_size if fold < self.n_splits - 1 else n_samples

            test_indices = indices[test_start:test_end]
            train_indices = np.concatenate([indices[:test_start], indices[test_end:]])

            yield train_indices, test_indices

    def cross_val_score(
        self, model: Eigenfaces, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """
        Perform cross-validation and return scores.

        Args:
            model: Eigenfaces model
            X: Data array
            y: Labels array

        Returns:
            Array of accuracy scores for each fold
        """
        scores = []

        for train_idx, test_idx in self.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Train model
            model.fit(X_train, y_train)

            # Predict
            y_pred = model.predict(X_test)

            # Calculate accuracy
            accuracy = np.mean(y_pred == y_test)
            scores.append(accuracy)

        return np.array(scores)


if __name__ == "__main__":
    # Example usage
    print("Eigenfaces Module - Example Usage")
    print("=" * 50)

    # Generate synthetic data for demonstration
    n_samples = 100
    n_features = 4096  # 64x64 images
    n_classes = 10

    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    # Create and train model
    model = Eigenfaces(n_components=20)
    model.fit(X, y)

    print(f"Training completed with {model.n_components} components")
    print(f"Variance explained: {model.get_cumulative_variance()[-1]:.2%}")

    # Make predictions
    predictions = model.predict(X[:5])
    print(f"Sample predictions: {predictions}")

    # Test reconstruction
    reconstructed = model.reconstruct(X[:1])
    reconstruction_error = np.linalg.norm(X[0] - reconstructed[0])
    print(f"Reconstruction error: {reconstruction_error:.4f}")
