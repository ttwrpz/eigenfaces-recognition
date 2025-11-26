# ORL Dataset Download Instructions

## Automatic Download (Try First)

Run the automated download script:
```bash
uv run python scripts/download_dataset.py
```

The script will try multiple mirrors automatically.

---

## Manual Download Options

If automatic download fails, use one of these methods:

### Option 1: Official AT&T Site (Recommended)

**URL:** https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html

**Steps:**
1. Visit the official page
2. Look for "Download the AT&T Database of Faces"
3. Download `att_faces.zip` or `att_faces.tar.gz`
4. Extract to `./data/raw/`
5. Rename folder to `orl_faces` if needed

**Direct download links to try:**
- https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip
- http://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip

---

### Option 2: GTDLBench Directory

**URL:** https://git-disl.github.io/GTDLBench/datasets/att_face_dataset/

**Steps:**
1. Visit the directory page
2. Look for downloadable archive files
3. Download the dataset
4. Extract to `./data/raw/orl_faces/`

---

### Option 3: Kaggle

**URL:** https://www.kaggle.com/datasets/kasikrit/att-database-of-faces

**Steps:**
1. Sign in to Kaggle (free account)
2. Download the dataset
3. Extract to `./data/raw/orl_faces/`

---

### Option 4: Alternative Mirrors

Try these alternative download links:

1. **GitHub (OpenCV samples):**
   - https://github.com/opencv/opencv/tree/master/samples/data
   - Look for face database samples

2. **Academic Mirrors:**
   - http://cam-orl.co.uk/facedatabase.html
   - Various university mirrors (search for "ORL face database")

3. **Google Search:**
   - Search: "AT&T ORL face database download"
   - Search: "att_faces.zip download"

---

## Required Dataset Structure

After downloading and extracting, your directory structure should look like this:

```
eigenfaces-recognition/
└── data/
    └── raw/
        └── orl_faces/
            ├── s1/
            │   ├── 1.pgm
            │   ├── 2.pgm
            │   ├── ...
            │   └── 10.pgm
            ├── s2/
            │   ├── 1.pgm
            │   ├── 2.pgm
            │   ├── ...
            │   └── 10.pgm
            ├── ...
            └── s40/
                ├── 1.pgm
                ├── 2.pgm
                ├── ...
                └── 10.pgm
```

**Key points:**
- Folder name: `orl_faces`
- 40 subdirectories: `s1` through `s40`
- Each subdirectory: 10 images named `1.pgm` through `10.pgm`
- Total: 400 images (40 subjects × 10 images)

---

## Verification

After setting up the dataset, verify it works:

```bash
cd src
uv run python -c "from preprocessing import ORLDatasetLoader; loader = ORLDatasetLoader('./data/raw/orl_faces'); images, labels, paths = loader.load_dataset(); print(f'Loaded {len(images)} images from {len(set(labels))} subjects')"
```

Expected output:
```
Loaded 400 images from 40 subjects
```

---

## Dataset Information

**Name:** ORL Database of Faces (AT&T Laboratories Cambridge)

**Details:**
- **Subjects:** 40 people
- **Images per subject:** 10
- **Total images:** 400
- **Image size:** 92×112 pixels (grayscale)
- **Format:** PGM (Portable Gray Map)
- **Variations:** Different times, lighting, expressions, accessories (glasses/no glasses)

**Use:** The dataset is available for research purposes.

**Citation:**
```
F. Samaria and A. Harter, "Parameterisation of a stochastic model for human
face identification," 2nd IEEE Workshop on Applications of Computer Vision,
Sarasota FL, December 1994.
```

---

## Troubleshooting

### Problem: Automatic download fails

**Solution:** Use manual download options above

### Problem: "403 Forbidden" or "404 Not Found"

**Solution:**
- Try different mirrors
- Use VPN if university site is blocked
- Download from Kaggle

### Problem: Wrong folder structure after extraction

**Solution:**
1. Check if extracted folder is named differently (e.g., `att_faces`)
2. Rename to `orl_faces`
3. Ensure subdirectories are `s1`, `s2`, etc. (not `1`, `2`)

### Problem: Images in wrong format

**Solution:**
- ORL dataset should be `.pgm` files
- If you have `.jpg` or `.png`, the preprocessing should still work
- Verify with test command above

### Problem: Dataset verification fails

**Solution:**
```bash
# Check directory structure
ls data/raw/orl_faces

# Should show: s1 s2 s3 ... s40

# Check one subject
ls data/raw/orl_faces/s1

# Should show: 1.pgm 2.pgm ... 10.pgm
```

---

## Quick Links

- **Official Page:** https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html
- **GTDLBench:** https://git-disl.github.io/GTDLBench/datasets/att_face_dataset/
- **Kaggle:** https://www.kaggle.com/datasets/kasikrit/att-database-of-faces
- **Wikipedia:** https://en.wikipedia.org/wiki/AT%26T_Laboratories_Cambridge

---

## Alternative Datasets (If ORL Unavailable)

If you absolutely cannot get the ORL dataset, these alternatives work with minimal code changes:

1. **Yale Faces:**
   - http://vision.ucsd.edu/content/yale-face-database
   - Similar structure, 15 subjects

2. **Extended Yale B:**
   - http://vision.ucsd.edu/~leekc/ExtYaleDatabase/ExtYaleB.html
   - More subjects, more variations

3. **LFW (Labeled Faces in the Wild):**
   - http://vis-www.cs.umass.edu/lfw/
   - Larger, more challenging dataset

**Note:** Using alternative datasets requires modifying the loader in `src/preprocessing.py`

---

## Need Help?

1. Check if dataset is downloadable: `uv run python scripts/download_dataset.py`
2. Try manual download from official site
3. Use Kaggle version (requires account)
4. Search for "ORL face database" or "AT&T face database"

---

**Last Updated:** Dataset URLs verified November 2025

**Recommended:** Try automatic download first, then use Kaggle if automatic fails (easiest manual option).
