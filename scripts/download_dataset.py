"""
ORL Face Database Downloader

Downloads and extracts the ORL (AT&T) face database.
"""

import os
import requests
import tarfile
import zipfile
from pathlib import Path
from tqdm import tqdm


def download_file(url: str, destination: str):
    """
    Download a file with progress bar.

    Args:
        url: URL to download from
        destination: Local file path to save to
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    os.makedirs(os.path.dirname(destination), exist_ok=True)

    with open(destination, 'wb') as file, tqdm(
        desc=destination,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)


def extract_tar_gz(archive_path: str, extract_to: str):
    """
    Extract tar.gz archive.

    Args:
        archive_path: Path to archive file
        extract_to: Directory to extract to
    """
    print(f"Extracting {archive_path}...")
    with tarfile.open(archive_path, 'r:gz') as tar:
        tar.extractall(path=extract_to)
    print("Extraction completed!")


def extract_zip(archive_path: str, extract_to: str):
    """
    Extract zip archive.

    Args:
        archive_path: Path to archive file
        extract_to: Directory to extract to
    """
    print(f"Extracting {archive_path}...")
    with zipfile.ZipFile(archive_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction completed!")


def download_orl_dataset(data_dir: str = "../data/raw"):
    """
    Download and extract ORL face database.

    Args:
        data_dir: Directory to save dataset
    """
    print("=" * 70)
    print("ORL FACE DATABASE DOWNLOADER")
    print("=" * 70)
    print()

    # Create data directory
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # ORL dataset URLs
    # Note: The original AT&T database has multiple mirrors
    urls = [
        "https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip",
        "http://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip",
        "https://github.com/opencv/opencv/raw/master/samples/data/att_faces.tar.gz",
    ]

    archive_path = data_dir / "orl_faces.zip"
    extract_path = data_dir

    # Try downloading from each URL
    downloaded = False
    for url in urls:
        try:
            print(f"Attempting to download from:\n{url}\n")
            download_file(url, str(archive_path))
            downloaded = True
            break
        except Exception as e:
            print(f"Failed to download from this URL: {e}")
            print("Trying next mirror...\n")

    if not downloaded:
        print("ERROR: Could not download dataset from any mirror.")
        print("\nManual download instructions - Try one of these options:")
        print("\nOption 1 - Official AT&T Site:")
        print("1. Visit: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
        print("2. Download the AT&T Database of Faces (att_faces.zip)")
        print(f"3. Extract to: {extract_path.absolute()}")
        print("4. Ensure the structure is: orl_faces/s1/, orl_faces/s2/, etc.")
        print("\nOption 2 - GTDLBench (Alternative):")
        print("1. Visit: https://git-disl.github.io/GTDLBench/datasets/att_face_dataset/")
        print("2. Download the dataset from available links")
        print(f"3. Extract to: {extract_path.absolute()}/orl_faces/")
        print("\nOption 3 - Kaggle:")
        print("1. Visit: https://www.kaggle.com/datasets/kasikrit/att-database-of-faces")
        print("2. Download and extract the dataset")
        print(f"3. Place in: {extract_path.absolute()}/orl_faces/")
        print("\nFinal structure should be:")
        print("  data/raw/orl_faces/s1/1.pgm, 2.pgm, ..., 10.pgm")
        print("  data/raw/orl_faces/s2/1.pgm, 2.pgm, ..., 10.pgm")
        print("  ...")
        print("  data/raw/orl_faces/s40/1.pgm, 2.pgm, ..., 10.pgm")
        return

    # Extract archive
    try:
        if archive_path.suffix == '.zip':
            extract_zip(str(archive_path), str(extract_path))
        elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
            extract_tar_gz(str(archive_path), str(extract_path))
        else:
            print(f"Unknown archive format: {archive_path.suffix}")
            return
    except Exception as e:
        print(f"Extraction failed: {e}")
        return

    # Verify dataset structure
    expected_dirs = [f"s{i}" for i in range(1, 41)]
    dataset_path = extract_path / "orl_faces"

    print("\nSearching for dataset structure...")
    print(f"Extract path: {extract_path.absolute()}")

    # Sometimes the extracted folder might be named differently
    possible_names = ["orl_faces", "att_faces", "ORL", "ATT", "att_face", "orl_face"]
    actual_dataset_path = None

    # First, check for known folder names
    for name in possible_names:
        test_path = extract_path / name
        print(f"Checking: {test_path}")
        if test_path.exists() and test_path.is_dir():
            # Verify it contains subject directories
            if (test_path / "s1").exists():
                actual_dataset_path = test_path
                print(f"✓ Found dataset at: {test_path}")
                break

    # If not found directly, scan all subdirectories
    if actual_dataset_path is None:
        print("\nScanning all subdirectories...")
        for item in extract_path.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                print(f"Checking directory: {item.name}")
                # Check if this directory contains s1, s2, s3
                if (item / "s1").exists() and (item / "s2").exists() and (item / "s3").exists():
                    actual_dataset_path = item
                    print(f"✓ Found dataset structure in: {item}")
                    break

    # Special case: s1, s2, etc. folders extracted directly into data/raw/
    if actual_dataset_path is None:
        print("\nChecking if subject folders were extracted directly...")
        if (extract_path / "s1").exists() and (extract_path / "s2").exists() and (extract_path / "s3").exists():
            print("✓ Found subject folders directly in extract directory!")
            print(f"Creating orl_faces directory and organizing files...")

            # Create orl_faces directory
            dataset_path.mkdir(exist_ok=True)

            # Move all s1-s40 folders into orl_faces
            import shutil
            for subject_id in range(1, 41):
                subject_folder = extract_path / f"s{subject_id}"
                if subject_folder.exists():
                    target = dataset_path / f"s{subject_id}"
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.move(str(subject_folder), str(target))
                    print(f"  Moved s{subject_id}/ to orl_faces/")

            actual_dataset_path = dataset_path
            print(f"✓ Organized into: {dataset_path}")
        else:
            print("\n✗ WARNING: Could not find ORL dataset structure after extraction.")
            print("\nExtracted files:")
            for item in extract_path.iterdir():
                print(f"  - {item.name} {'(dir)' if item.is_dir() else '(file)'}")
            print("\nExpected structure: A folder containing s1/, s2/, ..., s40/ subdirectories")
            print("Please verify the extracted files manually and ensure they match the structure.")
            return

    # Rename to standard name if needed
    if actual_dataset_path != dataset_path:
        print(f"\nRenaming {actual_dataset_path.name} to orl_faces...")
        if dataset_path.exists():
            import shutil
            print(f"Removing existing orl_faces directory...")
            shutil.rmtree(dataset_path)
        actual_dataset_path.rename(dataset_path)
        actual_dataset_path = dataset_path
        print(f"✓ Renamed to: {dataset_path}")

    # Verify all subject directories exist
    missing_dirs = []
    for subject_dir in expected_dirs:
        subject_path = actual_dataset_path / subject_dir
        if not subject_path.exists():
            missing_dirs.append(subject_dir)

    if missing_dirs:
        print(f"\nWARNING: Missing directories: {missing_dirs}")
    else:
        print(f"\n✓ All 40 subject directories verified!")

    # Count images
    total_images = 0
    for subject_dir in expected_dirs:
        subject_path = actual_dataset_path / subject_dir
        if subject_path.exists():
            images = list(subject_path.glob("*.pgm"))
            total_images += len(images)

    print(f"✓ Found {total_images} images (expected: 400)")

    # Clean up archive
    if archive_path.exists():
        archive_path.unlink()
        print(f"✓ Cleaned up archive file")

    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE!")
    print("=" * 70)
    print(f"\nDataset location: {actual_dataset_path.absolute()}")
    print("\nYou can now run:")
    print("  python src/main.py --train --data data/raw/orl_faces")
    print()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Download ORL face database")
    parser.add_argument(
        '--output',
        type=str,
        default='../data/raw',
        help='Output directory (default: ../data/raw)'
    )

    args = parser.parse_args()

    download_orl_dataset(args.output)


if __name__ == "__main__":
    main()
