"""
Unit tests for preprocessing module
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import FacePreprocessor, stratified_split, normalize_images


class TestFacePreprocessor:
    """Tests for FacePreprocessor class."""

    def test_flatten_unflatten(self):
        """Test image flattening and unflattening."""
        preprocessor = FacePreprocessor(target_size=(64, 64))

        # Create test image
        img = np.random.rand(64, 64)

        # Flatten and unflatten
        flat = preprocessor.flatten_image(img)
        unflat = preprocessor.unflatten_image(flat)

        assert flat.shape == (4096,)
        assert unflat.shape == (64, 64)
        np.testing.assert_array_almost_equal(img, unflat)

    def test_add_noise(self):
        """Test noise addition."""
        preprocessor = FacePreprocessor()

        img = np.ones((64, 64)) * 0.5
        noisy = preprocessor.add_noise(img, noise_level=0.1)

        # Check that noise was added
        assert not np.array_equal(img, noisy)

        # Check that values are still in valid range
        assert np.all(noisy >= 0)
        assert np.all(noisy <= 1)


class TestDataSplitting:
    """Tests for data splitting functions."""

    def test_stratified_split(self):
        """Test stratified splitting."""
        # Create synthetic data
        n_samples = 100
        n_features = 100
        n_classes = 10

        X = np.random.randn(n_samples, n_features)
        y = np.repeat(np.arange(n_classes), n_samples // n_classes)

        # Split
        X_train, X_test, y_train, y_test = stratified_split(
            X, y, n_train_per_class=8, random_state=42
        )

        # Check sizes
        assert len(X_train) == n_classes * 8
        assert len(X_test) == n_samples - n_classes * 8

        # Check that each class has correct number in training
        for cls in range(n_classes):
            assert np.sum(y_train == cls) == 8

    def test_normalize_images(self):
        """Test image normalization."""
        X = np.random.randn(10, 100)
        X_norm = normalize_images(X)

        # Check that vectors have unit length
        norms = np.linalg.norm(X_norm, axis=1)
        np.testing.assert_array_almost_equal(norms, np.ones(10))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
