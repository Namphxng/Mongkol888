"""Shared setup imported by every script.

Switches the working folder to the project root, so paths such as "data/train_dataset.csv"
or "oof/<run>_oof.npy" work no matter which folder a script is started from.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
