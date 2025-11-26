@echo off
REM Download ORL dataset
echo ========================================
echo ORL Dataset Downloader
echo ========================================
echo.
uv run python scripts/download_dataset.py
echo.
echo ========================================
echo Verifying dataset...
echo ========================================
echo.
uv run python scripts/verify_dataset.py
echo.
pause
