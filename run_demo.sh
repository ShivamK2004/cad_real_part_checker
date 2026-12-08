#!/usr/bin/env bash
# Runs every bundled sample and writes results to outputs/<name>/
set -e
cd "$(dirname "$0")"
for n in BG_00 BG_00_TestImage BG_00_TestImage2 BG_00_TestImage3; do
  python check_parts.py --real data/sample1/$n.png --cad data/sample1/FG_00.png \
    --mask data/sample1/Mask_00_00.bmp --json data/sample1/0000.json --out outputs/sample1_$n
done
python check_parts.py --real data/sample2/BG_00.png --cad data/sample2/FG_00.png \
  --mask data/sample2/Mask_00_00.bmp --json data/sample2/0000.json --out outputs/sample2
