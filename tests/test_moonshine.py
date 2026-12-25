from types import SimpleNamespace

import numpy as np

from localtc.config import Config
from localtc.models import radio_model, whisper_model
from localtc.stt.moonshine import MODEL, MoonshineTranscriber, create_transcriber
from localtc.stt.whisper import WhisperTranscriber


def test_model_selection():
    cfg = Config()
    cfg.voice.model = MODEL
    assert isinstance(create_transcriber(MODEL, device="cuda"), MoonshineTranscriber)
    assert create_transcriber(MODEL).choice.device == "cpu"
    assert isinstance(create_transcriber("base.en", device="cpu"), WhisperTranscriber)
    assert radio_model(cfg) == whisper_model(cfg) == MODEL


def test_moonshine_result_without_confidence(tmp_path):
    class FakeModel:
        def set_keyterms(self, terms):
            assert terms == []

        def transcribe_without_streaming(self, audio, rate):
            assert len(audio) == rate == 16000
            return SimpleNamespace(lines=[SimpleNamespace(text="Checklist")])

    transcriber = MoonshineTranscriber(models_dir=tmp_path, allow_download=False)
    transcriber._model = FakeModel()
    result = transcriber.transcribe(np.zeros(16000, dtype=np.float32), hotwords="checklist")
    assert result.text == "Checklist"
    assert result.confidence is None
    assert result.no_speech == 0
    assert result.audio_s == 1
