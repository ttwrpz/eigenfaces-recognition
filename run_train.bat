@echo off
REM Quick training script for Windows
cd src
uv run python main.py --train --data ../data/raw/orl_faces --components 50 %*
cd ..
