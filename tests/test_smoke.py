"""Exercise the audio-to-report pipeline without external recordings."""

import librosa
import numpy as np
import soundfile as sf

import psychoacoustics
import semantics


def test_click_track_report(tmp_path):
    cfg = psychoacoustics.FeatureConfig()
    duration = 10
    bpm = 120
    clicks = librosa.clicks(
        times=np.arange(0, duration, 60 / bpm),
        sr=cfg.sr,
        length=duration * cfg.sr,
    )
    path = tmp_path / "clicks.wav"
    sf.write(path, clicks, cfg.sr)

    features = psychoacoustics.extract_features(path, cfg)
    assert 110 <= features.tempo_bpm <= 130

    report = semantics.build_report(features, cfg)
    assert report["metadaten"]
    assert report["zeitlicher_verlauf"]
