#!/usr/bin/env bash
set -e

mkdir -p data
cd data

if [ -d "PennFudanPed" ]; then
    echo "PennFudanPed already exists, skipping download."
    exit 0
fi

wget https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip
unzip PennFudanPed.zip
rm PennFudanPed.zip

echo "Dataset downloaded to data/PennFudanPed"