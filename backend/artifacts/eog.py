import numpy as np

def generate_eye_blink(
    n_samples,
    fs=250,
    blink_duration_ms=300,
    amplitude=3.0
):
    """
    Generate a synthetic eye-blink waveform.
    """
    duration_samples = int((blink_duration_ms / 1000) * fs)

    t = np.linspace(0, 1, duration_samples)

    # Smooth Gaussian-like blink
    blink = amplitude * np.exp(-((t - 0.5) ** 2) / 0.02)

    # Zero-pad to full window length
    signal = np.zeros(n_samples)

    start = np.random.randint(0, n_samples - duration_samples)
    signal[start:start + duration_samples] = blink

    return signal

import numpy as np

def add_eye_blink(eeg, fs=250, blink_amp=5.0, blink_duration=0.25):
    """
    Simulate eye-blink artifacts.
    
    eeg: (channels, samples)
    fs : sampling frequency
    """

    corrupted = eeg.copy()
    n_channels, n_samples = corrupted.shape

    blink_len = int(blink_duration * fs)
    start = np.random.randint(0, n_samples - blink_len)

    blink = blink_amp * np.hanning(blink_len)

    # Eye blinks mostly affect frontal channels
    frontal_channels = [0, 1, 2, 3, 10, 11]  # Fp1, Fp2, F3, F4, F7, F8

    for ch in frontal_channels:
        corrupted[ch, start:start + blink_len] += blink

    return corrupted
