"""
Image Preprocessing Module for Eigenfaces

This module handles loading, preprocessing, and splitting of face image data.
"""

import os
import numpy as np
from PIL import Image
from typing import Tuple, List, Optional
import cv2


class FacePreprocessor:
    """Handles preprocessing of face images for eigenfaces algorithm."""

    def __init__(self, target_size: Tuple[int, int] = (64, 64)):
        """
        Initialize the preprocessor.

        Args:
            target_size: Target size for resized images (height, width)
        """
        self.target_size = target_size

    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load and preprocess a single image.

        Args:
            image_path: Path to the image file

        Returns:
            Preprocessed image as numpy array
        """
        # Load image using PIL
        img = Image.open(image_path)

        # Convert to grayscale if needed
        if img.mode != 'L':
            img = img.convert('L')

        # Resize to target size
        img = img.resize(self.target_size, Image.Resampling.LANCZOS)

        # Convert to numpy array
        img_array = np.array(img, dtype=np.float64)

        # Normalize to [0, 1]
        img_array = img_array / 255.0

        return img_array

    def flatten_image(self, image: np.ndarray) -> np.ndarray:
        """
        Flatten 2D image to 1D vector.

        Args:
            image: 2D image array

        Returns:
            1D flattened array
        """
        return image.flatten()

    def unflatten_image(self, vector: np.ndarray) -> np.ndarray:
        """
        Reshape 1D vector back to 2D image.

        Args:
            vector: 1D flattened array

        Returns:
            2D image array
        """
        return vector.reshape(self.target_size)

    def add_noise(self, image: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
        """
        Add Gaussian noise to image.

        Args:
            image: Input image array
            noise_level: Standard deviation of Gaussian noise

        Returns:
            Noisy image
        """
        noise = np.random.normal(0, noise_level, image.shape)
        noisy_image = image + noise
        # Clip to valid range
        noisy_image = np.clip(noisy_image, 0, 1)
        return noisy_image


class ORLDatasetLoader:
    """Loads and manages the ORL face database."""

    def __init__(self, data_path: str, preprocessor: Optional[FacePreprocessor] = None):
        """
        Initialize the dataset loader.

        Args:
            data_path: Path to ORL dataset directory
            preprocessor: FacePreprocessor instance (creates default if None)
        """
        self.data_path = data_path
        self.preprocessor = preprocessor or FacePreprocessor()

    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load complete ORL dataset.

        Returns:
            Tuple of (images, labels, image_paths)
            - images: (n_samples, n_features) array
            - labels: (n_samples,) array of subject IDs
            - image_paths: List of paths to original images
        """
        images = []
        labels = []
        image_paths = []

        # ORL dataset structure: s1, s2, ..., s40
        for subject_id in range(1, 41):
            subject_dir = os.path.join(self.data_path, f's{subject_id}')

            if not os.path.exists(subject_dir):
                print(f"Warning: Subject directory {subject_dir} not found")
                continue

            # Each subject has 10 images: 1.pgm, 2.pgm, ..., 10.pgm
            for img_num in range(1, 11):
                img_path = os.path.join(subject_dir, f'{img_num}.pgm')

                if not os.path.exists(img_path):
                    print(f"Warning: Image {img_path} not found")
                    continue

                # Load and preprocess image
                img = self.preprocessor.load_image(img_path)
                img_flat = self.preprocessor.flatten_image(img)

                images.append(img_flat)
                labels.append(subject_id - 1)  # 0-indexed labels
                image_paths.append(img_path)

        return np.array(images), np.array(labels), image_paths

    def load_subject_images(self, subject_id: int) -> np.ndarray:
        """
        Load all images for a specific subject.

        Args:
            subject_id: Subject ID (1-40)

        Returns:
            Array of images for the subject
        """
        images = []
        subject_dir = os.path.join(self.data_path, f's{subject_id}')

        for img_num in range(1, 11):
            img_path = os.path.join(subject_dir, f'{img_num}.pgm')
            if os.path.exists(img_path):
                img = self.preprocessor.load_image(img_path)
                img_flat = self.preprocessor.flatten_image(img)
                images.append(img_flat)

        return np.array(images)


def train_test_split(
    images: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into training and testing sets.

    Args:
        images: Image data array
        labels: Label array
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = len(images)
    indices = np.random.permutation(n_samples)

    n_test = int(n_samples * test_size)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = images[train_indices]
    X_test = images[test_indices]
    y_train = labels[train_indices]
    y_test = labels[test_indices]

    return X_train, X_test, y_train, y_test


def stratified_split(
    images: np.ndarray,
    labels: np.ndarray,
    n_train_per_class: int = 8,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset ensuring equal samples per class in training set.

    For ORL dataset with 10 images per subject, this ensures balanced splits.

    Args:
        images: Image data array
        labels: Label array
        n_train_per_class: Number of training samples per class
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    if random_state is not None:
        np.random.seed(random_state)

    train_indices = []
    test_indices = []

    unique_labels = np.unique(labels)

    for label in unique_labels:
        # Get all indices for this class
        class_indices = np.where(labels == label)[0]

        # Shuffle indices
        np.random.shuffle(class_indices)

        # Split into train and test
        train_indices.extend(class_indices[:n_train_per_class])
        test_indices.extend(class_indices[n_train_per_class:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    # Shuffle to mix classes
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)

    X_train = images[train_indices]
    X_test = images[test_indices]
    y_train = labels[train_indices]
    y_test = labels[test_indices]

    return X_train, X_test, y_train, y_test


def normalize_images(images: np.ndarray) -> np.ndarray:
    """
    Normalize image vectors to unit length.

    Args:
        images: Image data array (n_samples, n_features)

    Returns:
        Normalized image array
    """
    norms = np.linalg.norm(images, axis=1, keepdims=True)
    # Avoid division by zero
    norms = np.where(norms == 0, 1, norms)
    return images / norms


if __name__ == "__main__":
    # Example usage
    data_path = "../data/raw/orl_faces"

    if os.path.exists(data_path):
        loader = ORLDatasetLoader(data_path)
        images, labels, paths = loader.load_dataset()

        print(f"Loaded {len(images)} images")
        print(f"Image shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Unique subjects: {len(np.unique(labels))}")

        # Create train/test split
        X_train, X_test, y_train, y_test = stratified_split(
            images, labels, n_train_per_class=8, random_state=42
        )

        print(f"\nTrain set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
    else:
        print(f"Dataset not found at {data_path}")
        print("Please run scripts/download_dataset.py first")
