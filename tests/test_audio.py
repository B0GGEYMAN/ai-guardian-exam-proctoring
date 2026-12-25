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


def voiced_share(signal):
    vad = VoiceActivityDetector()
    return np.array([audio_features(x, vad)["audio_voiced"] for x in signal.reshape(-1, N)])


@pytest.mark.parametrize("gain", [0.1, 0.05, 0.02])
@pytest.mark.parametrize("word,gap", [(0.35, 0.25), (1.2, 0.6), (5.0, 0.5)])
def test_speech_behind_a_noise_gate_stays_speech(gain, word, gap):
    """A noise gate puts exact zeros between words; the floor must not climb to the words."""
    t = np.arange(120 * SAMPLE_RATE) / SAMPLE_RATE
    voice = sum(np.sin(2 * np.pi * 130 * k * t) / k for k in range(1, 12))
    gated = gain * voice / np.abs(voice).max() * (t % (word + gap) < word)
    assert voiced_share(gated)[-120:].mean() > 0.4  # the last minute


@pytest.mark.parametrize("offset", [0, 2000, 4000, 7000])
@pytest.mark.parametrize("begin", [0, 10])
def test_room_hum_is_no_speech_wherever_a_mute_begins(rng, begin, offset):
    """A mute rarely starts at the edge of a chunk, and some microphones start with zeros."""
    hum = np.tile(0.004 * (tone(100, 1) + tone(200, 0.7) + tone(300, 0.5)), 120)
    hum += rng.normal(0, 0.0003, len(hum))
    start = begin * SAMPLE_RATE + offset
    hum[start if begin else 0 : start + 2 * SAMPLE_RATE] = 0
    assert voiced_share(hum).max() == 0


def test_wav_is_resampled_and_mixed_down(tmp_path):
    t = np.arange(48000) / 48000
    left = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    wavfile.write(tmp_path / "a.wav", 48000, np.stack([left, left], 1))
    signal = load_wav(tmp_path / "a.wav")
    assert len(signal) == SAMPLE_RATE and np.abs(signal).max() == pytest.approx(0.5, abs=0.03)


def test_damaged_samples_do_not_deafen_the_detector(rng):
    vad = VoiceActivityDetector()
    damaged = np.array([np.nan, np.inf, -np.inf] * 3000, np.float32)
    for rate in (SAMPLE_RATE, 48_000):  # resampling would spread one NaN over its neighbours
        assert np.isfinite(to_mono_16k(damaged, rate)).all()
    audio_features(to_mono_16k(damaged, SAMPLE_RATE), vad)
    speech = [audio_features(0.08 * _speech(N, 130, i * N, rng), vad)["audio_voiced"] for i in range(8)]
    assert np.mean(speech) > 0.25


def test_short_and_invalid_audio():
    out = audio_features(np.zeros(10), VoiceActivityDetector())
    assert all(np.isfinite(v) for v in out.values())
    with pytest.raises(ValueError):
        to_mono_16k(np.zeros(10), 0)
