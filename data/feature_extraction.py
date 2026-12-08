"""rPSD feature extraction for ND-EINet.

1. Sliding windows use the strict rule ``start + window < n_samples``.
2. A 1-second Welch PSD (no explicit pre-filtering) is computed per channel.
3. Each of the 7 bands is integrated with Simpson's rule and divided by the
   PSD integral over the full spectrum -> relative band power (rPSD).
"""

import numpy as np
from scipy.integrate import simpson
from scipy.signal import welch

from .raw_data_reader import FILTER_BANK

WELCH_WINDOW_SEC = 1


def sliding_windows(data, window_length, step):
    """Split a 2-D ``(n_samples, n_channels)`` trial into fixed-size windows.

    A window is kept only while ``start + window_length < n_samples``.
    ``step`` is given in samples.  Returns an array of shape
    ``(n_windows, window_length, n_channels)``.
    """
    windows = []
    start = 0
    while start + window_length < data.shape[0]:
        windows.append(data[start:start + window_length])
        start += step
    return np.stack(windows)


def relative_bandpower(data, fs):
    """Relative band power for one window.

    Args:
        data: array of shape ``(n_channels, n_samples)``.
        fs: sampling rate in Hz.

    Returns:
        array of shape ``(n_channels, 7)``.
    """
    nperseg = int(WELCH_WINDOW_SEC * fs)
    freqs, psd = welch(data, fs, nperseg=nperseg)
    freq_res = freqs[1] - freqs[0]
    total = simpson(psd, dx=freq_res, axis=-1)

    powers = []
    for low, high in FILTER_BANK:
        idx = np.logical_and(freqs >= low, freqs <= high)
        band = simpson(psd[:, idx], dx=freq_res, axis=-1)
        powers.append(band / total)
    return np.asarray(powers).T


def extract_rpsd(windowed_trial, fs):
    """Convert one windowed trial to rPSD features.

    Args:
        windowed_trial: array ``(n_outer, n_sub, n_sub_samples, n_channels)``.
        fs: sampling rate in Hz.

    Returns:
        array ``(n_outer, n_sub, n_channels, 7)``.
    """
    n_outer, n_sub, _, n_channels = windowed_trial.shape
    features = np.empty((n_outer, n_sub, n_channels, len(FILTER_BANK)))
    for i in range(n_outer):
        for j in range(n_sub):
            # (n_sub_samples, n_channels) -> (n_channels, n_samples)
            features[i, j] = relative_bandpower(windowed_trial[i, j].T, fs)
    return features
