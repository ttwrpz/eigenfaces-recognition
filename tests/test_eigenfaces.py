"""
Unit tests for eigenfaces module
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from eigenfaces import Eigenfaces, CrossValidator


class TestEigenfaces:
    """Tests for Eigenfaces class."""

    @pytest.fixture
    def synthetic_data(self):
        """Create synthetic face data."""
        np.random.seed(42)
        n_samples = 100
        n_features = 64 * 64
        n_classes = 10

        X = np.random.randn(n_samples, n_features)
        y = np.repeat(np.arange(n_classes), n_samples // n_classes)

        return X, y

    def test_fit(self, synthetic_data):
        """Test model training."""
        X, y = synthetic_data

        model = Eigenfaces(n_components=20)
        model.fit(X, y)

        # Check that model components are created
        assert model.mean_face is not None
        assert model.eigenfaces is not None
        assert model.eigenvalues is not None
        assert model.eigenfaces.shape == (X.shape[1], 20)
        assert len(model.eigenvalues) == 20

    def test_project(self, synthetic_data):
        """Test projection to eigenspace."""
        X, y = synthetic_data

        model = Eigenfaces(n_components=20)
        model.fit(X, y)

        projections = model.project(X)

        assert projections.shape == (X.shape[0], 20)

    def test_reconstruct(self, synthetic_data):
        """Test face reconstruction."""
        X, y = synthetic_data

        model = Eigenfaces(n_components=20)
        model.fit(X, y)

        reconstructed = model.reconstruct(X[:5])

        assert reconstructed.shape == X[:5].shape

        # Reconstruction should not be perfect with limited components
        error = np.linalg.norm(X[:5] - reconstructed)
        assert error > 0

    def test_predict(self, synthetic_data):
        """Test prediction."""
        X, y = synthetic_data

        # Split data
        n_train = 80
        X_train, y_train = X[:n_train], y[:n_train]
        X_test, y_test = X[n_train:], y[n_train:]

        model = Eigenfaces(n_components=20)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert predictions.dtype == y.dtype

    def test_variance_explained(self, synthetic_data):
        """Test variance explained calculation."""
        X, y = synthetic_data

        model = Eigenfaces(n_components=20)
        model.fit(X, y)

        variance = model.get_variance_explained()
        cumulative = model.get_cumulative_variance()

        assert len(variance) == 20
        assert len(cumulative) == 20
        assert np.all(variance >= 0)
        assert np.all(variance <= 1)
        assert cumulative[-1] <= 1.0
        # Cumulative should be monotonically increasing
        assert np.all(np.diff(cumulative) >= 0)


class TestCrossValidator:
    """Tests for CrossValidator class."""

    def test_split(self):
        """Test data splitting."""
        X = np.random.randn(100, 50)
        y = np.random.randint(0, 10, 100)

        cv = CrossValidator(n_splits=5, random_state=42)

        splits = list(cv.split(X, y))

        assert len(splits) == 5

        for train_idx, test_idx in splits:
            assert len(train_idx) > 0
            assert len(test_idx) > 0
            # No overlap
            assert len(set(train_idx) & set(test_idx)) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
