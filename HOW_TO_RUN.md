# How to Run the Project

## Quick Commands (Windows)

### Option 1: Use Batch Files (Easiest)

```bash
# Train the model
run_train.bat

# Launch GUI
run_gui.bat

# Run experiments
run_experiments.bat
```

### Option 2: Manual Commands

#### Train and Evaluate
```bash
cd src
uv run python main.py --train --data ../data/raw/orl_faces --components 50
```

#### Launch GUI
```bash
cd src
uv run python gui_demo.py
```

#### Run Experiments
```bash
uv run python scripts/run_experiments.py
```

#### Download Dataset
```bash
# Option 1: Using batch file (recommended)
download_dataset.bat

# Option 2: Manual command
uv run python scripts/download_dataset.py
```

#### Verify Dataset
```bash
uv run python scripts/verify_dataset.py
```

#### Create Notebooks
```bash
uv run python scripts/create_notebooks.py
```

## First Time Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Download dataset:**
   ```bash
   uv run python scripts/download_dataset.py
   ```

3. **Test the system:**
   ```bash
   cd src
   uv run python main.py --train --data ../data/raw/orl_faces --components 20
   ```

## Command Reference

### Training Options

```bash
cd src
uv run python main.py --train --data ../data/raw/orl_faces [OPTIONS]

Options:
  --components N          Number of components (default: 50)
  --train-per-class N     Training samples per class (default: 8)
  --output DIR            Output directory (default: ../results)
  --seed N                Random seed (default: 42)
```

Example:
```bash
cd src
uv run python main.py --train --data ../data/raw/orl_faces --components 100 --seed 123
```

### Recognition

```bash
cd src
uv run python main.py --recognize IMAGE_PATH --model ../results/models/eigenfaces_model.pkl
```

### Experiments

Run all experiments:
```bash
uv run python scripts/run_experiments.py
```

Run specific experiment (1-5):
```bash
uv run python scripts/run_experiments.py --experiment 1
```

### Jupyter Notebooks

1. Create notebooks:
   ```bash
   uv run python scripts/create_notebooks.py
   ```

2. Launch Jupyter:
   ```bash
   uv run jupyter notebook
   ```

3. Open notebooks in `notebooks/` directory

## Project Structure

```
eigenfaces-recognition/
├── src/                      # Source code (run from here!)
│   ├── main.py              # CLI entry point
│   ├── gui_demo.py          # GUI application
│   ├── eigenfaces.py        # Core algorithm
│   ├── preprocessing.py     # Image processing
│   ├── recognition.py       # Recognition system
│   ├── evaluation.py        # Metrics
│   └── visualization.py     # Plotting
├── scripts/                  # Utility scripts (run from root)
│   ├── download_dataset.py
│   ├── run_experiments.py
│   └── create_notebooks.py
├── run_train.bat            # Quick train script
├── run_gui.bat              # Quick GUI launcher
└── run_experiments.bat      # Quick experiments script
```

## Common Tasks

### 1. Quick Test
```bash
cd src
uv run python main.py --train --data ../data/raw/orl_faces --components 20
cd ..
```

### 2. Full Training
```bash
run_train.bat
```
or
```bash
cd src
uv run python main.py --train --data ../data/raw/orl_faces --components 50
cd ..
```

### 3. Run All Experiments
```bash
run_experiments.bat
```
or
```bash
uv run python scripts/run_experiments.py
```

### 4. Interactive GUI
```bash
run_gui.bat
```
or
```bash
cd src
uv run python gui_demo.py
cd ..
```

### 5. Analysis Notebooks
```bash
uv run python scripts/create_notebooks.py
uv run jupyter notebook
```

## Troubleshooting

### "No module named 'eigenfaces'"

**Solution:** Make sure you're in the `src/` directory when running `main.py` or `gui_demo.py`:
```bash
cd src
uv run python main.py --help
```

### "Dataset not found"

**Solution:** Download the dataset first:
```bash
download_dataset.bat
# or
uv run python scripts/download_dataset.py
```

### "Could not find ORL dataset structure after extraction"

**Solution:** The download script now has improved detection and will:
1. Automatically find `att_faces` folder (from the zip)
2. Rename it to `orl_faces`
3. Verify the structure

**If still failing:**
```bash
# Verify what was downloaded
uv run python scripts/verify_dataset.py

# Check the data/raw directory manually
# You should see: data/raw/att_faces/ or data/raw/orl_faces/

# If att_faces exists, manually rename it:
# Rename data/raw/att_faces to data/raw/orl_faces
```

**Expected structure:**
```
data/raw/orl_faces/
├── s1/ (contains 1.pgm through 10.pgm)
├── s2/ (contains 1.pgm through 10.pgm)
...
└── s40/ (contains 1.pgm through 10.pgm)
```

### s1-s40 folders extracted directly into data/raw/

**Problem:** If you see folders s1, s2, ..., s40 directly in `data/raw/` instead of inside `orl_faces/`:

```
data/raw/
├── s1/
├── s2/
...
└── s40/
```

**Solution (Easiest):**
```bash
fix_dataset.bat
```

**Or manually:**
```bash
uv run python scripts/fix_dataset_structure.py
```

This will:
1. Create `data/raw/orl_faces/` directory
2. Move all s1-s40 folders into it
3. Verify the structure

**Or manually in File Explorer:**
1. Create folder: `data/raw/orl_faces/`
2. Move all `s1` through `s40` folders into `orl_faces/`
3. Final structure: `data/raw/orl_faces/s1/`, `data/raw/orl_faces/s2/`, etc.

### Import errors in Jupyter notebooks

**Solution:** The notebooks use `sys.path.insert(0, '../src')` which should work. Make sure you're running Jupyter from the project root.

## Output Locations

After running experiments/training:

- **Figures:** `results/figures/`
- **Models:** `results/models/`
- **Metrics:** `results/metrics/`
- **Notebooks:** `notebooks/`