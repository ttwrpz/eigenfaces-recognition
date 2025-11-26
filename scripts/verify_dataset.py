"""
Verify ORL Dataset Structure

Simple script to check if the dataset is properly set up.
"""

import os
from pathlib import Path


def verify_dataset(data_path: str = "./data/raw/orl_faces"):
    """
    Verify ORL dataset structure and report findings.

    Args:
        data_path: Path to dataset directory
    """
    print("=" * 70)
    print("ORL DATASET VERIFICATION")
    print("=" * 70)
    print()

    dataset_path = Path(data_path)

    # Check if main directory exists
    if not dataset_path.exists():
        print(f"✗ ERROR: Dataset directory not found at {dataset_path.absolute()}")
        print("\nPlease run: uv run python scripts/download_dataset.py")
        print("Or manually download the dataset - see DATASET_DOWNLOAD.md")
        return False

    print(f"✓ Dataset directory found: {dataset_path.absolute()}")
    print()

    # Check for subject directories
    expected_subjects = list(range(1, 41))
    found_subjects = []
    missing_subjects = []

    for subject_id in expected_subjects:
        subject_dir = dataset_path / f"s{subject_id}"
        if subject_dir.exists() and subject_dir.is_dir():
            found_subjects.append(subject_id)
        else:
            missing_subjects.append(subject_id)

    print(f"Subject directories: {len(found_subjects)}/40")

    if missing_subjects:
        print(f"✗ Missing subjects: {missing_subjects}")
        print()
    else:
        print("✓ All 40 subject directories found!")
        print()

    # Check images per subject
    total_images = 0
    subject_image_counts = {}

    for subject_id in found_subjects:
        subject_dir = dataset_path / f"s{subject_id}"
        images = list(subject_dir.glob("*.pgm"))
        image_count = len(images)
        total_images += image_count
        subject_image_counts[subject_id] = image_count

    print(f"Total images: {total_images}")
    print(f"Expected: 400 (40 subjects × 10 images)")
    print()

    # Check for subjects with wrong number of images
    incorrect_counts = {s: c for s, c in subject_image_counts.items() if c != 10}

    if incorrect_counts:
        print("⚠ Subjects with incorrect image counts:")
        for subject_id, count in incorrect_counts.items():
            print(f"  Subject {subject_id}: {count} images (expected 10)")
        print()
    else:
        print("✓ All subjects have 10 images!")
        print()

    # Sample a few images to verify they're readable
    print("Checking sample images...")
    sample_subjects = [1, 20, 40]
    sample_ok = True

    for subject_id in sample_subjects:
        if subject_id in found_subjects:
            subject_dir = dataset_path / f"s{subject_id}"
            test_image = subject_dir / "1.pgm"
            if test_image.exists():
                # Try to get file size to verify it's a real file
                size = test_image.stat().st_size
                print(f"  ✓ s{subject_id}/1.pgm ({size} bytes)")
            else:
                print(f"  ✗ s{subject_id}/1.pgm not found")
                sample_ok = False

    print()

    # Final verdict
    print("=" * 70)
    if len(found_subjects) == 40 and total_images == 400 and not incorrect_counts:
        print("✓ SUCCESS: Dataset is properly set up and ready to use!")
        print("=" * 70)
        print()
        print("Next steps:")
        print("  1. Run training: cd src && uv run python main.py --train --data ../data/raw/orl_faces")
        print("  2. Or use GUI: cd src && uv run python gui_demo.py")
        print("  3. Or run experiments: uv run python scripts/run_experiments.py")
        return True
    else:
        print("⚠ WARNING: Dataset has issues. Please check the errors above.")
        print("=" * 70)
        print()
        print("Possible solutions:")
        print("  1. Re-run download: uv run python scripts/download_dataset.py")
        print("  2. Manual download: see DATASET_DOWNLOAD.md")
        print("  3. Verify structure matches:")
        print("     data/raw/orl_faces/s1/1.pgm, 2.pgm, ..., 10.pgm")
        print("     data/raw/orl_faces/s2/1.pgm, 2.pgm, ..., 10.pgm")
        print("     ...")
        print("     data/raw/orl_faces/s40/1.pgm, 2.pgm, ..., 10.pgm")
        return False


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Verify ORL dataset structure")
    parser.add_argument(
        '--path',
        type=str,
        default='../data/raw/orl_faces',
        help='Path to ORL dataset directory'
    )

    args = parser.parse_args()

    success = verify_dataset(args.path)

    if not success:
        exit(1)


if __name__ == "__main__":
    main()
