"""
Face Recognition System

This module provides a complete face recognition pipeline using eigenfaces.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
import cv2
from eigenfaces import Eigenfaces
from preprocessing import FacePreprocessor


class FaceRecognitionSystem:
    """Complete face recognition system with unknown detection."""

    def __init__(
        self,
        n_components: int = 50,
        distance_threshold: Optional[float] = None,
        k_neighbors: int = 1
    ):
        """
        Initialize the recognition system.

        Args:
            n_components: Number of eigenfaces to use
            distance_threshold: Threshold for unknown face detection (None = auto)
            k_neighbors: Number of neighbors for k-NN classification
        """
        self.model = Eigenfaces(n_components=n_components)
        self.preprocessor = FacePreprocessor()
        self.distance_threshold = distance_threshold
        self.k_neighbors = k_neighbors
        self.label_names = {}  # Map from label index to name

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        label_names: Optional[Dict[int, str]] = None
    ):
        """
        Train the recognition system.

        Args:
            X: Training images (n_samples, n_features)
            y: Training labels (n_samples,)
            label_names: Optional mapping from label to name
        """
        self.model.fit(X, y)

        # Store label names
        if label_names is not None:
            self.label_names = label_names
        else:
            # Generate default names
            unique_labels = np.unique(y)
            self.label_names = {label: f"Person {label + 1}" for label in unique_labels}

        # Auto-compute threshold if not set
        if self.distance_threshold is None:
            self.distance_threshold = self._compute_auto_threshold()

        print(f"Training completed with {self.model.n_components} components")
        print(f"Distance threshold: {self.distance_threshold:.4f}")

    def _compute_auto_threshold(self) -> float:
        """
        Automatically compute distance threshold.

        Uses mean + 2*std of intra-class distances.

        Returns:
            Computed threshold value
        """
        # Project training faces
        projections = self.model.projected_training
        labels = self.model.training_labels

        intra_distances = []

        # Compute intra-class distances
        for label in np.unique(labels):
            class_projections = projections[labels == label]

            # Compute pairwise distances within class
            for i in range(len(class_projections)):
                for j in range(i + 1, len(class_projections)):
                    dist = np.linalg.norm(class_projections[i] - class_projections[j])
                    intra_distances.append(dist)

        intra_distances = np.array(intra_distances)

        # Threshold = mean + 2*std
        threshold = np.mean(intra_distances) + 2 * np.std(intra_distances)

        return threshold

    def recognize(
        self, X: np.ndarray, return_confidence: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Recognize faces with unknown detection.

        Args:
            X: Input images (n_samples, n_features)
            return_confidence: Whether to return confidence scores

        Returns:
            Tuple of (predictions, distances, confidences)
            - predictions: Predicted labels (-1 for unknown)
            - distances: Minimum distances to training faces
            - confidences: Confidence scores (0-1)
        """
        # Get predictions and distances
        predictions, distances = self.model.predict_with_distance(X, k=self.k_neighbors)

        # Apply threshold for unknown detection
        unknown_mask = distances > self.distance_threshold
        predictions[unknown_mask] = -1  # -1 indicates unknown

        if return_confidence:
            # Convert distances to confidence scores
            # Confidence = 1 - (distance / threshold)
            confidences = 1 - (distances / self.distance_threshold)
            confidences = np.clip(confidences, 0, 1)
            return predictions, distances, confidences
        else:
            return predictions, distances, None

    def recognize_single(
        self, image: np.ndarray
    ) -> Tuple[int, str, float, float]:
        """
        Recognize a single face image.

        Args:
            image: Single flattened image

        Returns:
            Tuple of (label, name, distance, confidence)
        """
        # Ensure 2D array
        if image.ndim == 1:
            image = image.reshape(1, -1)

        predictions, distances, confidences = self.recognize(image)

        label = predictions[0]
        distance = distances[0]
        confidence = confidences[0]

        # Get name
        if label == -1:
            name = "Unknown"
        else:
            name = self.label_names.get(label, f"Person {label + 1}")

        return label, name, distance, confidence

    def recognize_from_path(self, image_path: str) -> Tuple[int, str, float, float]:
        """
        Recognize face from image file path.

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (label, name, distance, confidence)
        """
        # Load and preprocess image
        img = self.preprocessor.load_image(image_path)
        img_flat = self.preprocessor.flatten_image(img)

        return self.recognize_single(img_flat)

    def batch_recognize(
        self, images: np.ndarray
    ) -> List[Dict[str, any]]:
        """
        Recognize multiple faces and return detailed results.

        Args:
            images: Multiple images (n_samples, n_features)

        Returns:
            List of recognition results with details
        """
        predictions, distances, confidences = self.recognize(images)

        results = []
        for i, (label, dist, conf) in enumerate(zip(predictions, distances, confidences)):
            if label == -1:
                name = "Unknown"
            else:
                name = self.label_names.get(label, f"Person {label + 1}")

            results.append({
                'image_index': i,
                'label': label,
                'name': name,
                'distance': dist,
                'confidence': conf,
                'is_unknown': label == -1
            })

        return results

    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the trained model.

        Returns:
            Dictionary with model information
        """
        variance_explained = self.model.get_cumulative_variance()

        return {
            'n_components': self.model.n_components,
            'n_training_samples': len(self.model.training_faces),
            'n_classes': len(np.unique(self.model.training_labels)),
            'variance_explained': variance_explained[-1],
            'distance_threshold': self.distance_threshold,
            'k_neighbors': self.k_neighbors
        }

    def save(self, filepath: str):
        """
        Save the recognition system.

        Args:
            filepath: Path to save file
        """
        import pickle

        system_data = {
            'model': self.model,
            'distance_threshold': self.distance_threshold,
            'k_neighbors': self.k_neighbors,
            'label_names': self.label_names
        }

        with open(filepath, 'wb') as f:
            pickle.dump(system_data, f)

        print(f"Recognition system saved to {filepath}")

    def load(self, filepath: str):
        """
        Load a saved recognition system.

        Args:
            filepath: Path to saved file
        """
        import pickle

        with open(filepath, 'rb') as f:
            system_data = pickle.load(f)

        self.model = system_data['model']
        self.distance_threshold = system_data['distance_threshold']
        self.k_neighbors = system_data['k_neighbors']
        self.label_names = system_data['label_names']

        print(f"Recognition system loaded from {filepath}")


class RealtimeRecognizer:
    """Real-time face recognition from camera."""

    def __init__(self, recognition_system: FaceRecognitionSystem):
        """
        Initialize real-time recognizer.

        Args:
            recognition_system: Trained FaceRecognitionSystem instance
        """
        self.system = recognition_system
        self.preprocessor = FacePreprocessor()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a frame.

        Args:
            frame: Input frame (BGR image)

        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces

    def recognize_frame(
        self, frame: np.ndarray
    ) -> List[Dict[str, any]]:
        """
        Detect and recognize faces in a frame.

        Args:
            frame: Input frame (BGR image)

        Returns:
            List of recognition results with bounding boxes
        """
        faces = self.detect_faces(frame)
        results = []

        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]

            # Convert to grayscale
            face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

            # Resize to target size
            face_resized = cv2.resize(
                face_gray,
                self.preprocessor.target_size,
                interpolation=cv2.INTER_LANCZOS4
            )

            # Normalize and flatten
            face_normalized = face_resized.astype(np.float64) / 255.0
            face_flat = face_normalized.flatten()

            # Recognize
            label, name, distance, confidence = self.system.recognize_single(face_flat)

            results.append({
                'bbox': (x, y, w, h),
                'label': label,
                'name': name,
                'distance': distance,
                'confidence': confidence
            })

        return results

    def run_camera(self, camera_index: int = 0, display: bool = True):
        """
        Run real-time recognition from camera.

        Args:
            camera_index: Camera device index
            display: Whether to display results
        """
        cap = cv2.VideoCapture(camera_index)

        print("Press 'q' to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Recognize faces
            results = self.recognize_frame(frame)

            # Draw results
            for result in results:
                x, y, w, h = result['bbox']
                name = result['name']
                confidence = result['confidence']

                # Draw bounding box
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                # Draw label
                label_text = f"{name} ({confidence:.2f})"
                cv2.putText(
                    frame, label_text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )

            if display:
                cv2.imshow('Face Recognition', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Face Recognition System - Example Usage")
    print("=" * 50)

    # This would normally load real data
    print("Please use this module with actual face data from preprocessing.py")
