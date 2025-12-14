import numpy as np

def add_motion_artifact(
    eeg,
    max_shift=3.0,
    min_duration=50,
    max_duration=300
):
    """
    Simulate motion artifact as baseline shift + recovery

    eeg: (channels, samples)
    """
    corrupted = eeg.copy()
    n_channels, n_samples = eeg.shape

    # Random start time
    start = np.random.randint(0, n_samples - max_duration)
    duration = np.random.randint(min_duration, max_duration)

    # Random baseline shift
    shift = np.random.uniform(-max_shift, max_shift)

    # Apply baseline shift
    corrupted[:, start:start+duration] += shift

    # Smooth recovery
    recovery_len = min(200, n_samples - (start + duration))
    recovery = np.linspace(shift, 0, recovery_len)

    corrupted[:, start+duration:start+duration+recovery_len] += recovery

    return corrupted
