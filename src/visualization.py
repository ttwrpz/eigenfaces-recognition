"""
Visualization Module

This module provides comprehensive visualization tools for eigenfaces analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from typing import Optional, Tuple, List
from preprocessing import FacePreprocessor


class EigenfaceVisualizer:
    """Visualization tools for eigenfaces analysis."""

    def __init__(self, image_shape: Tuple[int, int] = (64, 64)):
        """
        Initialize visualizer.

        Args:
            image_shape: Shape of face images (height, width)
        """
        self.image_shape = image_shape
        self.preprocessor = FacePreprocessor(target_size=image_shape)

    def plot_eigenfaces(
        self,
        eigenfaces: np.ndarray,
        n_display: int = 16,
        title: str = "Eigenfaces",
        figsize: Optional[Tuple[int, int]] = None,
        cmap: str = 'gray'
    ) -> plt.Figure:
        """
        Plot a grid of eigenfaces.

        Args:
            eigenfaces: Eigenface vectors (n_features, n_components)
            n_display: Number of eigenfaces to display
            title: Plot title
            figsize: Figure size (auto if None)
            cmap: Colormap

        Returns:
            Matplotlib figure
        """
        n_display = min(n_display, eigenfaces.shape[1])

        # Calculate grid size
        n_cols = int(np.ceil(np.sqrt(n_display)))
        n_rows = int(np.ceil(n_display / n_cols))

        if figsize is None:
            figsize = (n_cols * 2, n_rows * 2)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.atleast_2d(axes)

        for i in range(n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col]

            if i < n_display:
                # Get eigenface and reshape
                eigenface = eigenfaces[:, i].reshape(self.image_shape)

                # Normalize for display
                eigenface_normalized = (eigenface - eigenface.min()) / \
                                     (eigenface.max() - eigenface.min() + 1e-8)

                ax.imshow(eigenface_normalized, cmap=cmap)
                ax.set_title(f'Eigenface {i+1}', fontsize=10)
            else:
                ax.axis('off')

            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig

    def plot_mean_face(
        self,
        mean_face: np.ndarray,
        title: str = "Mean Face",
        figsize: Tuple[int, int] = (6, 6),
        cmap: str = 'gray'
    ) -> plt.Figure:
        """
        Plot the mean face.

        Args:
            mean_face: Mean face vector
            title: Plot title
            figsize: Figure size
            cmap: Colormap

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        mean_face_img = mean_face.reshape(self.image_shape)
        ax.imshow(mean_face_img, cmap=cmap)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('off')

        plt.tight_layout()
        return fig

    def plot_variance_explained(
        self,
        variance_ratios: np.ndarray,
        cumulative: bool = True,
        title: str = "Variance Explained by Components",
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot variance explained by principal components.

        Args:
            variance_ratios: Variance ratio for each component
            cumulative: Whether to plot cumulative variance
            title: Plot title
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        n_components = len(variance_ratios)
        components = np.arange(1, n_components + 1)

        if cumulative:
            cumulative_variance = np.cumsum(variance_ratios)
            ax.plot(components, cumulative_variance, 'b-', linewidth=2, marker='o',
                   markersize=4, label='Cumulative Variance')

            # Add threshold lines
            for threshold in [0.8, 0.9, 0.95]:
                idx = np.argmax(cumulative_variance >= threshold)
                if cumulative_variance[idx] >= threshold:
                    ax.axhline(y=threshold, color='r', linestyle='--', alpha=0.5,
                             label=f'{threshold*100:.0f}% threshold')
                    ax.axvline(x=idx+1, color='r', linestyle='--', alpha=0.5)
                    ax.text(idx+1, threshold, f'  {idx+1} components',
                           verticalalignment='bottom')

            ax.set_ylabel('Cumulative Variance Explained', fontsize=12)
        else:
            ax.bar(components, variance_ratios, color='skyblue', edgecolor='navy')
            ax.set_ylabel('Variance Explained', fontsize=12)

        ax.set_xlabel('Principal Component', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()
        return fig

    def plot_reconstruction_comparison(
        self,
        original: np.ndarray,
        reconstructed: np.ndarray,
        n_components: int,
        title: str = "Reconstruction Comparison",
        figsize: Tuple[int, int] = (12, 6),
        cmap: str = 'gray'
    ) -> plt.Figure:
        """
        Compare original and reconstructed face.

        Args:
            original: Original face vector
            reconstructed: Reconstructed face vector
            n_components: Number of components used
            title: Plot title
            figsize: Figure size
            cmap: Colormap

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)

        # Original
        original_img = original.reshape(self.image_shape)
        axes[0].imshow(original_img, cmap=cmap)
        axes[0].set_title('Original', fontsize=12)
        axes[0].axis('off')

        # Reconstructed
        reconstructed_img = reconstructed.reshape(self.image_shape)
        axes[1].imshow(reconstructed_img, cmap=cmap)
        axes[1].set_title(f'Reconstructed ({n_components} components)', fontsize=12)
        axes[1].axis('off')

        # Difference
        difference = np.abs(original_img - reconstructed_img)
        im = axes[2].imshow(difference, cmap='hot')
        axes[2].set_title('Absolute Difference', fontsize=12)
        axes[2].axis('off')
        plt.colorbar(im, ax=axes[2], fraction=0.046)

        # Compute error
        mse = np.mean((original - reconstructed) ** 2)
        fig.suptitle(f'{title}\nMSE: {mse:.6f}', fontsize=14, fontweight='bold')

        plt.tight_layout()
        return fig

    def plot_reconstruction_quality_vs_components(
        self,
        n_components_list: List[int],
        mse_list: List[float],
        title: str = "Reconstruction Quality vs Components",
        figsize: Tuple[int, int] = (10, 6)
    ) -> plt.Figure:
        """
        Plot reconstruction quality as function of components.

        Args:
            n_components_list: List of component counts
            mse_list: List of corresponding MSE values
            title: Plot title
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(n_components_list, mse_list, 'b-', linewidth=2, marker='o',
               markersize=8, label='MSE')

        ax.set_xlabel('Number of Components', fontsize=12)
        ax.set_ylabel('Mean Squared Error', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()
        return fig

    def plot_face_space_2d(
        self,
        projections: np.ndarray,
        labels: np.ndarray,
        component_x: int = 0,
        component_y: int = 1,
        title: str = "Face Space Visualization",
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        """
        Visualize faces in 2D eigenspace.

        Args:
            projections: Projected faces (n_samples, n_components)
            labels: Face labels
            component_x: Component for x-axis
            component_y: Component for y-axis
            title: Plot title
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        unique_labels = np.unique(labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                projections[mask, component_x],
                projections[mask, component_y],
                c=[colors[i]],
                label=f'Subject {label+1}',
                alpha=0.6,
                s=50
            )

        ax.set_xlabel(f'Component {component_x+1}', fontsize=12)
        ax.set_ylabel(f'Component {component_y+1}', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)

        # Only show legend if not too many classes
        if len(unique_labels) <= 20:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

        plt.tight_layout()
        return fig

    def plot_sample_faces(
        self,
        faces: np.ndarray,
        labels: Optional[np.ndarray] = None,
        n_display: int = 20,
        title: str = "Sample Faces",
        figsize: Optional[Tuple[int, int]] = None,
        cmap: str = 'gray'
    ) -> plt.Figure:
        """
        Plot a grid of sample faces.

        Args:
            faces: Face vectors (n_samples, n_features)
            labels: Optional labels for faces
            n_display: Number of faces to display
            title: Plot title
            figsize: Figure size
            cmap: Colormap

        Returns:
            Matplotlib figure
        """
        n_display = min(n_display, len(faces))

        # Calculate grid size
        n_cols = int(np.ceil(np.sqrt(n_display)))
        n_rows = int(np.ceil(n_display / n_cols))

        if figsize is None:
            figsize = (n_cols * 2, n_rows * 2)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.atleast_2d(axes).flatten()

        for i in range(len(axes)):
            ax = axes[i]

            if i < n_display:
                face_img = faces[i].reshape(self.image_shape)
                ax.imshow(face_img, cmap=cmap)

                if labels is not None:
                    ax.set_title(f'Subject {labels[i]+1}', fontsize=10)
                else:
                    ax.set_title(f'Face {i+1}', fontsize=10)
            else:
                ax.axis('off')

            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig

    def plot_recognition_result(
        self,
        query_face: np.ndarray,
        predicted_label: int,
        confidence: float,
        distance: float,
        similar_faces: Optional[np.ndarray] = None,
        similar_labels: Optional[np.ndarray] = None,
        title: str = "Recognition Result",
        figsize: Tuple[int, int] = (12, 6),
        cmap: str = 'gray'
    ) -> plt.Figure:
        """
        Visualize recognition result with similar faces.

        Args:
            query_face: Query face vector
            predicted_label: Predicted label
            confidence: Confidence score
            distance: Distance to nearest match
            similar_faces: Most similar faces
            similar_labels: Labels of similar faces
            title: Plot title
            figsize: Figure size
            cmap: Colormap

        Returns:
            Matplotlib figure
        """
        n_similar = len(similar_faces) if similar_faces is not None else 0
        n_plots = 1 + n_similar

        fig, axes = plt.subplots(1, n_plots, figsize=figsize)
        if n_plots == 1:
            axes = [axes]

        # Query face
        query_img = query_face.reshape(self.image_shape)
        axes[0].imshow(query_img, cmap=cmap)

        if predicted_label == -1:
            label_text = "Unknown"
        else:
            label_text = f"Subject {predicted_label+1}"

        axes[0].set_title(
            f'Query\n{label_text}\nConf: {confidence:.2f}\nDist: {distance:.3f}',
            fontsize=10
        )
        axes[0].axis('off')

        # Similar faces
        if similar_faces is not None:
            for i in range(n_similar):
                similar_img = similar_faces[i].reshape(self.image_shape)
                axes[i+1].imshow(similar_img, cmap=cmap)
                axes[i+1].set_title(f'Match {i+1}\nSubject {similar_labels[i]+1}',
                                   fontsize=10)
                axes[i+1].axis('off')

        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig


def plot_accuracy_vs_components(
    n_components_list: List[int],
    accuracies: List[float],
    std_devs: Optional[List[float]] = None,
    title: str = "Accuracy vs Number of Components",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot accuracy as function of component count.

    Args:
        n_components_list: List of component counts
        accuracies: List of accuracy values
        std_devs: Optional standard deviations
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(n_components_list, accuracies, 'b-', linewidth=2, marker='o',
           markersize=8, label='Accuracy')

    if std_devs is not None:
        accuracies_arr = np.array(accuracies)
        std_devs_arr = np.array(std_devs)
        ax.fill_between(
            n_components_list,
            accuracies_arr - std_devs_arr,
            accuracies_arr + std_devs_arr,
            alpha=0.3,
            label='±1 std dev'
        )

    # Mark optimal point
    optimal_idx = np.argmax(accuracies)
    ax.plot(n_components_list[optimal_idx], accuracies[optimal_idx],
           'r*', markersize=20, label='Optimal')

    ax.set_xlabel('Number of Components', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    return fig


def save_figure(fig: plt.Figure, filepath: str, dpi: int = 300):
    """
    Save figure to file.

    Args:
        fig: Matplotlib figure
        filepath: Output path
        dpi: Resolution
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    print(f"Figure saved to {filepath}")


if __name__ == "__main__":
    print("Visualization Module - Example Usage")
    print("=" * 50)

    # Generate synthetic eigenfaces
    np.random.seed(42)
    image_shape = (64, 64)
    n_features = image_shape[0] * image_shape[1]
    n_components = 25

    eigenfaces = np.random.randn(n_features, n_components)
    mean_face = np.random.rand(n_features)

    # Create visualizer
    visualizer = EigenfaceVisualizer(image_shape)

    # Plot eigenfaces
    fig1 = visualizer.plot_eigenfaces(eigenfaces, n_display=16)
    print("Eigenfaces visualization created")

    # Plot mean face
    fig2 = visualizer.plot_mean_face(mean_face)
    print("Mean face visualization created")

    # Plot variance explained
    variance_ratios = np.random.exponential(0.1, n_components)
    variance_ratios = variance_ratios / variance_ratios.sum()
    variance_ratios = np.sort(variance_ratios)[::-1]

    fig3 = visualizer.plot_variance_explained(variance_ratios)
    print("Variance explained plot created")

    plt.show()
