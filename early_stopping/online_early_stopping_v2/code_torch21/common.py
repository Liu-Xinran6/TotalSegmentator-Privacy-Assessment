"""Shared settings for the training-privacy experiment (membership inference on a small
TotalSegmentator-style model).

Data never lives in this repository. Everything derived from patient scans (preprocessed
volumes, splits = membership lists, per-scan scores, QC images) is written to DATA_DIR, which
sits outside the git repo.
"""
import os
from pathlib import Path

# Local layout: <...>/Privacy and Big Data/TotalSegmentator/Project KUL 26-27/training_privacy/common.py
#   -> <...>/Privacy and Big Data/data_training_privacy
# Elsewhere (e.g. Colab) set TRAINING_PRIVACY_DATA_DIR or pass paths explicitly to the scripts.
_here = Path(__file__).resolve()
DATA_DIR = Path(os.environ.get(
    "TRAINING_PRIVACY_DATA_DIR",
    _here.parents[3] / "data_training_privacy" if len(_here.parents) > 3 else Path.cwd() / "data_training_privacy",
))

TARGET_SPACING_MM = 8.0

# Output label -> list of TotalSegmentator mask files that are merged into it.
# Label 0 is background. Lung lobes are merged per side.
ORGANS = {
    1: ("liver", ["liver"]),
    2: ("spleen", ["spleen"]),
    3: ("kidney_left", ["kidney_left"]),
    4: ("kidney_right", ["kidney_right"]),
    5: ("pancreas", ["pancreas"]),
    6: ("stomach", ["stomach"]),
    7: ("aorta", ["aorta"]),
    8: ("lung_left", ["lung_upper_lobe_left", "lung_lower_lobe_left"]),
    9: ("lung_right", ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]),
    10: ("urinary_bladder", ["urinary_bladder"]),
}
NUM_CLASSES = len(ORGANS) + 1

# CT intensities are clipped to this HU range before downsampling, so that the padding value
# outside the scanner's field of view (often -3024) does not drag averages down.
HU_CLIP = (-1024.0, 2000.0)

# A scan is usable for the experiment if at least one organ covers this many 8 mm voxels
# (30 voxels * 0.512 ml = ~15 ml). Scans of only the head or legs have no usable organ.
MIN_ORGAN_VOXELS = 30
