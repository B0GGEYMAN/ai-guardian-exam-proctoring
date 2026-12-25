import numpy as np
import pytest
from scipy.io import wavfile

from ai_guardian.audio import VoiceActivityDetector, audio_features, load_wav, mfcc
from ai_guardian.audio.features import SAMPLE_RATE, to_mono_16k
from ai_guardian.synthetic import _speech

N = SAMPLE_RATE // 2


def tone(hz, amplitude=0.1, n=N):
    return amplitude * np.sin(2 * np.pi * hz * np.arange(n) / SAMPLE_RATE)


def test_tone_features():
    out = audio_features(tone(1000), VoiceActivityDetector())
    assert out["audio_rms_db"] == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=0.2)
    assert out["audio_zcr"] == pytest.approx(2 * 1000 / SAMPLE_RATE, rel=0.05)
    assert out["audio_centroid"] == pytest.approx(1000, rel=0.03)


def test_flatness_separates_noise_from_tone(rng):
    vad = VoiceActivityDetector()
    noise = audio_features(rng.normal(0, 0.05, N), vad)["audio_flatness"]
    assert noise > 0.4 > audio_features(tone(500), vad)["audio_flatness"]


def test_mfcc_shape_and_loudness_only_moves_c0(rng):
    signal = rng.normal(0, 0.05, N)
    quiet, loud = mfcc(signal), mfcc(signal * 4)
    assert quiet.shape == (48, 13)
    np.testing.assert_allclose(quiet[:, 1:], loud[:, 1:], atol=0.05)
    assert (loud[:, 0] > quiet[:, 0]).all()


def test_vad_hears_speech_but_not_silence_noise_or_clicks(rng):
    vad = VoiceActivityDetector()

    def voiced(signal):
        return audio_features(signal + rng.normal(0, 0.001, N), vad)["audio_voiced"]

    assert np.mean([voiced(np.zeros(N)) for _ in range(6)]) < 0.05
    clicks = np.zeros(N)
    clicks[1000:1400] = rng.normal(0, 0.2, 400) * np.exp(-np.arange(400) / 60)
    assert voiced(clicks) < 0.1
    assert voiced(rng.normal(0, 0.05, N)) < 0.1
    assert np.mean([voiced(0.08 * _speech(N, 130, i * N, rng)) for i in range(8)]) > 0.25


def test_muted_microphone_does_not_turn_room_hum_into_speech(rng):
    vad = VoiceActivityDetector()
    hum = 0.004 * (tone(100, 1) + tone(200, 0.7) + tone(300, 0.5))

    def voiced(signal):
        return audio_features(signal, vad)["audio_voiced"]

    assert max(voiced(hum + rng.normal(0, 0.0003, N)) for _ in range(6)) == 0
    assert max(voiced(np.zeros(N)) for _ in range(6)) == 0
    assert max(voiced(hum + rng.normal(0, 0.0003, N)) for _ in range(6)) == 0


def test_wav_is_resampled_and_mixed_down(tmp_path):
    t = np.arange(48000) / 48000
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    wavfile.write(tmp_path / "a.wav", 48000, np.stack([left, left], 1))
    signal = load_wav(tmp_path / "a.wav")
    assert len(signal) == SAMPLE_RATE and np.abs(signal).max() == pytest.approx(0.5, abs=0.03)


def test_damaged_samples_do_not_deafen_the_detector(rng):
    vad = VoiceActivityDetector()
    damaged = np.array([np.nan, np.inf, -np.inf] * 3000, np.float32)
    audio_features(to_mono_16k(damaged, SAMPLE_RATE), vad)
    speech = [audio_features(0.08 * _speech(N, 130, i * N, rng), vad)["audio_voiced"] for i in range(8)]
    assert np.mean(speech) > 0.25


def test_short_and_invalid_audio():
    out = audio_features(np.zeros(10), VoiceActivityDetector())
    assert all(np.isfinite(v) for v in out.values())
    with pytest.raises(ValueError):
        to_mono_16k(np.zeros(10), 0)
