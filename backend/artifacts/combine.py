import numpy as np
from .eog import add_eye_blink
from .motion import add_motion_artifact
from .powerline import add_powerline_noise


def add_all_artifacts(clean_eeg, fs=250):
    """
    Apply multiple EEG artifacts:
    - Eye blink (EOG)
    - Motion artifact
    - Power-line noise (50 Hz)

    clean_eeg: np.ndarray (channels, samples)
    """
    corrupted = clean_eeg.copy()

    # Eye blink (mostly frontal channels)
    corrupted = add_eye_blink(corrupted, fs=fs)

    # Motion artifact
    corrupted = add_motion_artifact(corrupted)

    # Power-line noise
    corrupted = add_powerline_noise(corrupted, fs=fs)

    return corrupted
