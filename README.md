# Face Recognition Using Eigenfaces

**CSC262 Linear Algebra for Computer Science - Mini Project**

## Team Members
- **Theerawat Patthawee** - ID: 67130500840
- **Napat Chang-ekwong** - ID: 67130800853

## Project Overview

This project implements a face recognition system using the Eigenfaces algorithm, which applies Principal Component Analysis (PCA) to reduce the dimensionality of face images and perform recognition tasks.

## Features

- **PCA-based Eigenfaces Implementation**: Complete implementation from scratch using NumPy
- **Face Recognition Pipeline**: Preprocessing, training, and recognition modules
- **Comprehensive Experiments**: Testing various parameters and conditions
- **Visualization Tools**: Eigenfaces display, variance plots, confusion matrices
- **GUI Demo Application**: Interactive face recognition interface
- **Performance Evaluation**: Accuracy metrics, confusion matrices, ROC analysis

## Project Structure

```
eigenfaces-recognition/
├── src/
│   ├── preprocessing.py       # Image preprocessing utilities
│   ├── eigenfaces.py          # Core PCA eigenfaces algorithm
│   ├── recognition.py         # Face recognition system
│   ├── evaluation.py          # Performance metrics
│   ├── visualization.py       # Plotting and visualization
│   ├── gui_demo.py           # GUI application
│   └── main.py               # Main entry point
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_eigenfaces_implementation.ipynb
│   └── 03_experiments.ipynb
├── scripts/
│   ├── download_dataset.py   # ORL dataset downloader
│   └── run_experiments.py    # Automated experiments
├── tests/
│   ├── test_preprocessing.py
│   └── test_eigenfaces.py
│   └── verify_dataset.py
│   └── create_notebooks.py
├── data/
│   └── raw/orl_faces/        # ORL face database
├── results/
│   ├── figures/              # Generated visualizations
│   ├── models/               # Saved models
│   └── metrics/              # Performance data
└── pyproject.toml            # UV package configuration
```

## Setup Instructions

### Prerequisites
- Python 3.11 or higher
- UV package manager (install from https://github.com/astral-sh/uv)

### Installation

1. Clone or navigate to the project directory:
```bash
cd eigenfaces-recognition
```

2. Install dependencies using UV:
```bash
uv sync
```

3. Download the ORL face database:
```bash
uv run python scripts/download_dataset.py
```

**Note:** If automatic download fails, see `DATASET_DOWNLOAD.md` for manual download instructions and alternative sources (Kaggle, GTDLBench, etc.)

## Usage

### Running the Main Application
```bash
uv run python src/main.py
```

### Running Experiments
```bash
uv run python scripts/run_experiments.py
```

### Launching GUI Demo
```bash
uv run python src/gui_demo.py
```

### Working with Notebooks
```bash
uv run jupyter notebook
```

## Experiments

The project includes five comprehensive experiments:

1. **Optimal Components Analysis**: Determine the best number of principal components
2. **Noise Robustness Testing**: Evaluate performance under different noise levels
3. **Training Size Impact**: Analyze accuracy vs. training data size
4. **Computation Time Analysis**: Measure training and prediction speed
5. **Distance Threshold Optimization**: Find optimal thresholds for unknown face detection

## Dataset

The project uses the **ORL Database of Faces** (AT&T Laboratories Cambridge):
- 40 subjects
- 10 images per subject
- Total: 400 images
- Variations: lighting, expressions, accessories

## Key Algorithms

### Principal Component Analysis (PCA)
1. Compute mean face: μ = (1/n)∑xi
2. Center data: Φi = xi - μ
3. Calculate covariance matrix: C = (1/n)∑ΦiΦiᵀ
4. Compute eigenvalues and eigenvectors
5. Select top k eigenvectors (eigenfaces)
6. Project faces to eigenspace

### Recognition Process
1. Project query face to eigenspace
2. Compute distances to all known faces
3. Use k-NN for classification
4. Apply threshold for unknown detection

## Results Summary

Expected performance metrics:
- Accuracy: ~92% with 50 components
- Recognition speed: <50ms per face
- Training time: <5s for 320 training images

## Technologies Used

- **NumPy**: Matrix operations and eigenvalue decomposition
- **Matplotlib & Seaborn**: Visualization
- **OpenCV**: Image processing
- **scikit-learn**: Evaluation metrics
- **Tkinter/PIL**: GUI development

## References

1. Wenyi, R. Chellappa, P. J. Phillips and A. Rosenfeld, "Face recognition: A literature survey," ACM Computing Surveys, vol. 35, no. 4, pp. 399-458, 2003. 
2. M. Turk and A. Pentland, "Eigenfaces for recognition," Journal of Cognitive Neuroscience, vol. 3, no. 1, pp. 71-86, 1991. 
3. I. T. Jolliffe, Principal Component Analysis, 2 ed., New York: Springer, 2002. 
4. A. L. Cambridge, "The ORL Database of Faces," AT&T Laboratories Cambridge, 1994. [Online]. Available: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html.
5. P. N. Belhumeur, J. P. Hespanha and D. J. Kriegman, "Eigenfaces vs. fisherfaces: Recognition using class specific linear projection," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 19, no. 7, pp. 711-720, 1997. 


## License

This project is created for educational purposes as part of CSC262 Linear Algebra for Computer Science, SIT, KMUTT course.