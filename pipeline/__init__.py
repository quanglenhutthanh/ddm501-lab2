"""
ML Pipeline for Movie Rating Prediction
DDM501 - Lab 2: ML Pipeline & Experiment Tracking
"""

import os
from pathlib import Path

# Keep the dataset inside the project (data/ is git-ignored). Set here because
# surprise reads this variable once, when it is first imported.
os.environ.setdefault(
    "SURPRISE_DATA_FOLDER",
    os.path.join(Path(__file__).resolve().parent.parent, "data", ""),
)

__version__ = "1.0.0"
