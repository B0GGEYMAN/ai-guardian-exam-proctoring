"""Audio frame features (RMS, ZCR, spectral shape, MFCC) and voice activity.

The voice activity detector (VAD) answers "is there speech-like sound", never
"who is speaking" or "what was said".
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
FRAME = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
EPS = 1e-10
NO_SIGNAL_DB = -90.0  # below one step of 16-bit sound: a muted or missing microphone


def to_mono_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    """Convert int or float PCM (n,) or (n, channels) to float32 mono 16 kHz."""
    samples = np.asarray(samples)
    if samples.dtype == np.uint8:
        samples = (samples.astype(np.float32) - 128) / 128
    elif samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / np.iinfo(samples.dtype).max
    # Float files can hold NaN or infinity; resampling would smear it over the chunk.
    samples = np.nan_to_num(samples.astype(np.float32), posinf=0.0, neginf=0.0)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate <= 0:
        raise ValueError("sample rate must be positive")
    if rate != SAMPLE_RATE and len(samples):
        divisor = np.gcd(SAMPLE_RATE, int(rate))
        samples = resample_poly(samples, SAMPLE_RATE // divisor, int(rate) // divisor)
    return samples.astype(np.float32)


def load_wav(path: str | Path) -> np.ndarray:
    rate, samples = wavfile.read(path)
    return to_mono_16k(samples, rate)


def frame_signal(signal: np.ndarray) -> np.ndarray:
    """Split into overlapping 25 ms frames, zero-padding short input."""
    if len(signal) < FRAME:
        signal = np.pad(signal, (0, FRAME - len(signal)))
    return np.lib.stride_tricks.sliding_window_view(signal, FRAME)[::HOP]


@lru_cache(maxsize=4)
def mel_filterbank(n_mels: int = 26) -> np.ndarray:
    """Triangular mel filters over the rFFT bins, shape (n_mels, bins)."""
    top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
    hz = 700 * (10 ** (np.linspace(0, top, n_mels + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    left, centre, right = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    rising = (bins - left) / (centre - left)
    falling = (right - bins) / (right - centre)
    return np.maximum(0, np.minimum(rising, falling))


def power_spectrum(frames: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.rfft(frames * np.hamming(FRAME), N_FFT)) ** 2 / N_FFT


def _mfcc(power: np.ndarray, count: int) -> np.ndarray:
    return dct(np.log(power @ mel_filterbank().T + EPS), norm="ortho", axis=1)[:, :count]


def mfcc(signal: np.ndarray, count: int = 13) -> np.ndarray:
    """MFCCs per frame, shape (frames, count)."""
    return _mfcc(power_spectrum(frame_signal(signal)), count)


class VoiceActivityDetector:
    """Energy + spectral VAD with a slowly adapting noise floor.

    A frame counts as voiced when it is ``margin_db`` above the floor, tonal
    rather than noise-like (low spectral flatness) and has most of its energy
    in the 100-4000 Hz speech band. State carries over between chunks.
    """

    def __init__(self, margin_db: float = 9.0, max_flatness: float = 0.35,
                 min_band: float = 0.6, min_db: float = -55.0):
        self.margin_db, self.max_flatness = margin_db, max_flatness
        self.min_band, self.min_db = min_band, min_db
        self.floor_db: float | None = None
        self._silent = True  # the last frame carried no signal

    def voiced(self, rms_db: np.ndarray, flatness: np.ndarray, band: np.ndarray) -> np.ndarray:
        silent = rms_db <= NO_SIGNAL_DB
        gap_begins = (np.diff(silent.astype(int), prepend=int(self._silent)) == 1).any()
        self._silent = bool(silent[-1])
        mask = np.zeros(len(rms_db), bool)
        if not silent.all():
            quiet = float(np.percentile(rms_db[~silent], 10))
            if self.floor_db is None:
                # Cap the first estimate so that starting mid-speech is not "silence".
                self.floor_db = min(quiet, -40.0)
            mask = (
                (rms_db > max(self.floor_db + self.margin_db, self.min_db))
                & (flatness < self.max_flatness)
                & (band > self.min_band)
            )
            if not silent.any():
                # Fall quickly to a quieter room, rise slowly so that speech stays speech.
                rate = 0.5 if quiet < self.floor_db else 0.02
                self.floor_db += rate * (quiet - self.floor_db)
        # Exact zeros say nothing about the room. They come from a mute, once, or from a
        # noise gate, between all words. Each gap therefore pulls the floor down a little:
        # one mute leaves room hum below it, while a gate soon sinks it far below speech.
        if gap_begins and self.floor_db is not None:
            self.floor_db += 0.2 * (self.min_db - self.margin_db - self.floor_db)
        return mask


def audio_features(signal: np.ndarray, vad: VoiceActivityDetector, n_mfcc: int = 5) -> dict:
    """Chunk-level means of the frame features plus the voiced-frame ratio."""
    frames = frame_signal(np.asarray(signal, np.float32))
    power = power_spectrum(frames)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    total = power.sum(1) + EPS
    rms_db = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-6)
    zcr = (np.diff(np.signbit(frames), axis=1)).mean(1)
    centroid = power @ freqs / total
    speech = (freqs >= 100) & (freqs <= 4000)
    in_band = power[:, speech]
    flatness = np.exp(np.log(in_band + EPS).mean(1)) / (in_band.mean(1) + EPS)
    band = in_band.sum(1) / total
    voiced = vad.voiced(rms_db, flatness, band)
    out = {
        "audio_rms_db": float(rms_db.mean()),
        "audio_zcr": float(zcr.mean()),
        "audio_centroid": float(centroid.mean()),
        "audio_flatness": float(flatness.mean()),
        "audio_voiced": float(voiced.mean()),
    }
    coefficients = _mfcc(power, n_mfcc).mean(0)
    out.update({f"mfcc_{i}": float(c) for i, c in enumerate(coefficients)})
    return out
