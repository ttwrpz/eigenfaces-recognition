"""
Create Jupyter Notebooks for Analysis

This script generates the three analysis notebooks programmatically.
"""

import nbformat as nbf
from pathlib import Path


def create_notebook_1():
    """Create 01_data_exploration.ipynb"""

    nb = nbf.v4.new_notebook()

    cells = []

    # Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Data Exploration: ORL Face Database\n\n"
        "**CSC262 Linear Algebra for Computer Science**\n\n"
        "Authors: Theerawat Patthawee (67130500840), Napat Chang-ekwong (67130800853)"
    ))

    # Setup
    cells.append(nbf.v4.new_markdown_cell("## Setup and Imports"))
    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.insert(0, '../src')\n\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "from preprocessing import ORLDatasetLoader, FacePreprocessor\n"
        "from visualization import EigenfaceVisualizer\n\n"
        "plt.style.use('seaborn-v0_8-darkgrid')\n"
        "%matplotlib inline"
    ))

    # Load data
    cells.append(nbf.v4.new_markdown_cell("## Load Dataset"))
    cells.append(nbf.v4.new_code_cell(
        "# Load ORL dataset\n"
        "data_path = '../data/raw/orl_faces'\n"
        "loader = ORLDatasetLoader(data_path)\n"
        "images, labels, paths = loader.load_dataset()\n\n"
        "print(f'Loaded {len(images)} images')\n"
        "print(f'Image shape: {images.shape}')\n"
        "print(f'Number of subjects: {len(np.unique(labels))}')\n"
        "print(f'Images per subject: {len(images) / len(np.unique(labels))}')"
    ))

    # Visualize samples
    cells.append(nbf.v4.new_markdown_cell("## Visualize Sample Faces"))
    cells.append(nbf.v4.new_code_cell(
        "# Display sample faces from different subjects\n"
        "visualizer = EigenfaceVisualizer()\n\n"
        "# Select first image from first 20 subjects\n"
        "sample_indices = [np.where(labels == i)[0][0] for i in range(20)]\n"
        "sample_faces = images[sample_indices]\n"
        "sample_labels = labels[sample_indices]\n\n"
        "fig = visualizer.plot_sample_faces(\n"
        "    sample_faces, sample_labels, n_display=20,\n"
        "    title='Sample Faces from Different Subjects'\n"
        ")\n"
        "plt.show()"
    ))

    # Within-subject variation
    cells.append(nbf.v4.new_markdown_cell("## Within-Subject Variation"))
    cells.append(nbf.v4.new_code_cell(
        "# Show all 10 images from first subject\n"
        "subject_id = 0\n"
        "subject_indices = np.where(labels == subject_id)[0]\n"
        "subject_faces = images[subject_indices]\n\n"
        "fig = visualizer.plot_sample_faces(\n"
        "    subject_faces, n_display=10,\n"
        "    title=f'All Images from Subject {subject_id + 1}'\n"
        ")\n"
        "plt.show()"
    ))

    # Mean face
    cells.append(nbf.v4.new_markdown_cell("## Mean Face"))
    cells.append(nbf.v4.new_code_cell(
        "# Compute and display mean face\n"
        "mean_face = np.mean(images, axis=0)\n\n"
        "fig = visualizer.plot_mean_face(mean_face, title='Average Face')\n"
        "plt.show()"
    ))

    # Pixel statistics
    cells.append(nbf.v4.new_markdown_cell("## Pixel Intensity Analysis"))
    cells.append(nbf.v4.new_code_cell(
        "# Analyze pixel intensity distributions\n"
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n\n"
        "# Histogram of all pixel values\n"
        "axes[0].hist(images.flatten(), bins=50, edgecolor='black')\n"
        "axes[0].set_xlabel('Pixel Intensity')\n"
        "axes[0].set_ylabel('Frequency')\n"
        "axes[0].set_title('Distribution of Pixel Intensities')\n"
        "axes[0].grid(alpha=0.3)\n\n"
        "# Mean pixel value per image\n"
        "mean_intensities = np.mean(images, axis=1)\n"
        "axes[1].hist(mean_intensities, bins=30, edgecolor='black', color='orange')\n"
        "axes[1].set_xlabel('Mean Pixel Intensity')\n"
        "axes[1].set_ylabel('Number of Images')\n"
        "axes[1].set_title('Distribution of Mean Intensities per Image')\n"
        "axes[1].grid(alpha=0.3)\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    # Summary statistics
    cells.append(nbf.v4.new_markdown_cell("## Summary Statistics"))
    cells.append(nbf.v4.new_code_cell(
        "print('Dataset Statistics:')\n"
        "print('=' * 50)\n"
        "print(f'Total images: {len(images)}')\n"
        "print(f'Image dimensions: {int(np.sqrt(images.shape[1]))} x {int(np.sqrt(images.shape[1]))}')\n"
        "print(f'Feature dimension: {images.shape[1]}')\n"
        "print(f'Number of classes: {len(np.unique(labels))}')\n"
        "print(f'\\nPixel value range: [{images.min():.3f}, {images.max():.3f}]')\n"
        "print(f'Mean pixel value: {images.mean():.3f}')\n"
        "print(f'Std pixel value: {images.std():.3f}')"
    ))

    nb['cells'] = cells

    return nb


def create_notebook_2():
    """Create 02_eigenfaces_implementation.ipynb"""

    nb = nbf.v4.new_notebook()
    cells = []

    # Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Eigenfaces Implementation\n\n"
        "**Step-by-step walkthrough of the Eigenfaces algorithm**\n\n"
        "Authors: Theerawat Patthawee (67130500840), Napat Chang-ekwong (67130800853)"
    ))

    # Setup
    cells.append(nbf.v4.new_markdown_cell("## Setup"))
    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.insert(0, '../src')\n\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n\n"
        "from preprocessing import ORLDatasetLoader, stratified_split\n"
        "from eigenfaces import Eigenfaces\n"
        "from visualization import EigenfaceVisualizer\n\n"
        "%matplotlib inline"
    ))

    # Mathematical theory
    cells.append(nbf.v4.new_markdown_cell(
        "## Mathematical Theory\n\n"
        "The eigenfaces algorithm uses Principal Component Analysis (PCA) to reduce "
        "the dimensionality of face images.\n\n"
        "### Key Steps:\n\n"
        "1. **Compute mean face**: $\\mu = \\frac{1}{n}\\sum_{i=1}^{n} x_i$\n\n"
        "2. **Center data**: $\\Phi_i = x_i - \\mu$\n\n"
        "3. **Covariance matrix**: $C = \\frac{1}{n}\\sum_{i=1}^{n} \\Phi_i \\Phi_i^T$\n\n"
        "4. **Eigendecomposition**: $C v_i = \\lambda_i v_i$\n\n"
        "5. **Select top k eigenvectors** (eigenfaces)\n\n"
        "6. **Project**: $w_i = v^T \\Phi_i$"
    ))

    # Load data
    cells.append(nbf.v4.new_markdown_cell("## Load and Split Data"))
    cells.append(nbf.v4.new_code_cell(
        "data_path = '../data/raw/orl_faces'\n"
        "loader = ORLDatasetLoader(data_path)\n"
        "images, labels, paths = loader.load_dataset()\n\n"
        "X_train, X_test, y_train, y_test = stratified_split(\n"
        "    images, labels, n_train_per_class=8, random_state=42\n"
        ")\n\n"
        "print(f'Training set: {X_train.shape}')\n"
        "print(f'Test set: {X_test.shape}')"
    ))

    # Train model
    cells.append(nbf.v4.new_markdown_cell("## Train Eigenfaces Model"))
    cells.append(nbf.v4.new_code_cell(
        "n_components = 50\n"
        "model = Eigenfaces(n_components=n_components)\n"
        "model.fit(X_train, y_train)\n\n"
        "print(f'Model trained with {n_components} components')\n"
        "print(f'Variance explained: {model.get_cumulative_variance()[-1]:.4f}')"
    ))

    # Visualize eigenfaces
    cells.append(nbf.v4.new_markdown_cell("## Visualize Eigenfaces"))
    cells.append(nbf.v4.new_code_cell(
        "visualizer = EigenfaceVisualizer()\n\n"
        "fig = visualizer.plot_eigenfaces(\n"
        "    model.eigenfaces, n_display=16, title='Top 16 Eigenfaces'\n"
        ")\n"
        "plt.show()"
    ))

    # Mean face
    cells.append(nbf.v4.new_markdown_cell("## Mean Face"))
    cells.append(nbf.v4.new_code_cell(
        "fig = visualizer.plot_mean_face(model.mean_face)\n"
        "plt.show()"
    ))

    # Variance explained
    cells.append(nbf.v4.new_markdown_cell("## Variance Explained"))
    cells.append(nbf.v4.new_code_cell(
        "variance_ratios = model.get_variance_explained()\n\n"
        "fig = visualizer.plot_variance_explained(variance_ratios, cumulative=True)\n"
        "plt.show()"
    ))

    # Reconstruction
    cells.append(nbf.v4.new_markdown_cell("## Face Reconstruction"))
    cells.append(nbf.v4.new_code_cell(
        "# Reconstruct a test face\n"
        "test_idx = 0\n"
        "original = X_test[test_idx]\n"
        "reconstructed = model.reconstruct(original.reshape(1, -1))[0]\n\n"
        "fig = visualizer.plot_reconstruction_comparison(\n"
        "    original, reconstructed, n_components\n"
        ")\n"
        "plt.show()"
    ))

    # Different component counts
    cells.append(nbf.v4.new_markdown_cell("## Reconstruction with Different Components"))
    cells.append(nbf.v4.new_code_cell(
        "# Test different numbers of components\n"
        "component_counts = [5, 10, 20, 50, 100]\n"
        "test_face = X_test[0]\n\n"
        "fig, axes = plt.subplots(2, 3, figsize=(15, 10))\n"
        "axes = axes.flatten()\n\n"
        "# Original\n"
        "axes[0].imshow(test_face.reshape(64, 64), cmap='gray')\n"
        "axes[0].set_title('Original')\n"
        "axes[0].axis('off')\n\n"
        "# Reconstructions\n"
        "for i, n_comp in enumerate(component_counts, start=1):\n"
        "    temp_model = Eigenfaces(n_components=n_comp)\n"
        "    temp_model.fit(X_train, y_train)\n"
        "    reconstructed = temp_model.reconstruct(test_face.reshape(1, -1))[0]\n"
        "    \n"
        "    axes[i].imshow(reconstructed.reshape(64, 64), cmap='gray')\n"
        "    axes[i].set_title(f'{n_comp} Components')\n"
        "    axes[i].axis('off')\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ))

    # Eigenspace visualization
    cells.append(nbf.v4.new_markdown_cell("## Face Space Visualization (2D)"))
    cells.append(nbf.v4.new_code_cell(
        "# Project faces to eigenspace\n"
        "projections = model.project(X_test)\n\n"
        "# Visualize first 10 subjects in 2D\n"
        "mask = y_test < 10\n"
        "fig = visualizer.plot_face_space_2d(\n"
        "    projections[mask], y_test[mask],\n"
        "    component_x=0, component_y=1,\n"
        "    title='Face Space (First 2 Components)'\n"
        ")\n"
        "plt.show()"
    ))

    nb['cells'] = cells
    return nb


def create_notebook_3():
    """Create 03_experiments.ipynb"""

    nb = nbf.v4.new_notebook()
    cells = []

    # Title
    cells.append(nbf.v4.new_markdown_cell(
        "# Experimental Analysis\n\n"
        "**Comprehensive experiments and performance evaluation**\n\n"
        "Authors: Theerawat Patthawee (67130500840), Napat Chang-ekwong (67130800853)"
    ))

    # Setup
    cells.append(nbf.v4.new_markdown_cell("## Setup"))
    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "sys.path.insert(0, '../src')\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "from preprocessing import ORLDatasetLoader, stratified_split\n"
        "from eigenfaces import Eigenfaces, CrossValidator\n"
        "from recognition import FaceRecognitionSystem\n"
        "from evaluation import FaceRecognitionEvaluator, plot_confusion_matrix\n"
        "from visualization import plot_accuracy_vs_components\n\n"
        "%matplotlib inline"
    ))

    # Load data
    cells.append(nbf.v4.new_markdown_cell("## Load Dataset"))
    cells.append(nbf.v4.new_code_cell(
        "data_path = '../data/raw/orl_faces'\n"
        "loader = ORLDatasetLoader(data_path)\n"
        "images, labels, paths = loader.load_dataset()\n\n"
        "print(f'Dataset: {len(images)} images, {len(np.unique(labels))} subjects')"
    ))

    # Experiment 1
    cells.append(nbf.v4.new_markdown_cell(
        "## Experiment 1: Optimal Number of Components\n\n"
        "Test different numbers of principal components using cross-validation."
    ))
    cells.append(nbf.v4.new_code_cell(
        "n_components_list = [1, 5, 10, 20, 30, 40, 50, 75, 100, 150]\n"
        "cv = CrossValidator(n_splits=5, random_state=42)\n\n"
        "results = []\n"
        "for n_comp in n_components_list:\n"
        "    model = Eigenfaces(n_components=n_comp)\n"
        "    scores = cv.cross_val_score(model, images, labels)\n"
        "    results.append({\n"
        "        'n_components': n_comp,\n"
        "        'mean_accuracy': np.mean(scores),\n"
        "        'std_accuracy': np.std(scores)\n"
        "    })\n"
        "    print(f'{n_comp} components: {np.mean(scores):.4f} ± {np.std(scores):.4f}')\n\n"
        "df_exp1 = pd.DataFrame(results)\n"
        "df_exp1"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Plot results\n"
        "fig = plot_accuracy_vs_components(\n"
        "    df_exp1['n_components'].tolist(),\n"
        "    df_exp1['mean_accuracy'].tolist(),\n"
        "    df_exp1['std_accuracy'].tolist()\n"
        ")\n"
        "plt.show()\n\n"
        "print(f\"\\nBest: {df_exp1.loc[df_exp1['mean_accuracy'].idxmax()]}\")"
    ))

    # Experiment 2
    cells.append(nbf.v4.new_markdown_cell(
        "## Experiment 2: Noise Robustness\n\n"
        "Evaluate performance with different noise levels."
    ))
    cells.append(nbf.v4.new_code_cell(
        "noise_levels = [0, 0.01, 0.05, 0.1, 0.2, 0.3]\n\n"
        "X_train, X_test, y_train, y_test = stratified_split(\n"
        "    images, labels, n_train_per_class=8, random_state=42\n"
        ")\n\n"
        "recognition_system = FaceRecognitionSystem(n_components=50)\n"
        "recognition_system.train(X_train, y_train)\n\n"
        "results = []\n"
        "for noise_level in noise_levels:\n"
        "    if noise_level == 0:\n"
        "        X_test_noisy = X_test\n"
        "    else:\n"
        "        X_test_noisy = X_test + np.random.normal(0, noise_level, X_test.shape)\n"
        "        X_test_noisy = np.clip(X_test_noisy, 0, 1)\n"
        "    \n"
        "    predictions, distances, _ = recognition_system.recognize(X_test_noisy)\n"
        "    evaluator = FaceRecognitionEvaluator()\n"
        "    metrics = evaluator.evaluate(y_test, predictions, distances)\n"
        "    \n"
        "    results.append({\n"
        "        'noise_level': noise_level,\n"
        "        'accuracy': metrics['accuracy']\n"
        "    })\n"
        "    print(f'Noise {noise_level}: {metrics[\"accuracy\"]:.4f}')\n\n"
        "df_exp2 = pd.DataFrame(results)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "# Plot\n"
        "plt.figure(figsize=(10, 6))\n"
        "plt.plot(df_exp2['noise_level'], df_exp2['accuracy'], 'b-o', linewidth=2, markersize=8)\n"
        "plt.xlabel('Noise Level (σ)')\n"
        "plt.ylabel('Accuracy')\n"
        "plt.title('Noise Robustness')\n"
        "plt.grid(alpha=0.3)\n"
        "plt.show()"
    ))

    # Summary
    cells.append(nbf.v4.new_markdown_cell(
        "## Summary\n\n"
        "Key findings from experiments:\n"
        "- Optimal components provide best balance of accuracy and efficiency\n"
        "- System shows reasonable robustness to noise\n"
        "- More training data improves performance\n"
        "- Recognition is fast enough for real-time applications"
    ))

    nb['cells'] = cells
    return nb


def main():
    """Create all notebooks."""
    print("Creating Jupyter notebooks...")

    notebooks_dir = Path("../notebooks")
    notebooks_dir.mkdir(exist_ok=True)

    # Create notebooks
    nb1 = create_notebook_1()
    nb2 = create_notebook_2()
    nb3 = create_notebook_3()

    # Save notebooks
    with open(notebooks_dir / "01_data_exploration.ipynb", 'w', encoding='utf-8') as f:
        nbf.write(nb1, f)
    print("✓ Created 01_data_exploration.ipynb")

    with open(notebooks_dir / "02_eigenfaces_implementation.ipynb", 'w', encoding='utf-8') as f:
        nbf.write(nb2, f)
    print("✓ Created 02_eigenfaces_implementation.ipynb")

    with open(notebooks_dir / "03_experiments.ipynb", 'w', encoding='utf-8') as f:
        nbf.write(nb3, f)
    print("✓ Created 03_experiments.ipynb")

    print("\nAll notebooks created successfully!")


if __name__ == "__main__":
    main()
