"""CPU-only English Moonshine speech recognition for push-to-talk audio."""
import time
from pathlib import Path

from localtc.stt.whisper import Choice, SttResult, default_models_dir, SAMPLE_RATE

MODEL = "moonshine-medium"
# The model catalog shipped with moonshine-voice 0.1.6.
MODEL_PATH = Path("download.moonshine.ai/model/medium-streaming-en/quantized_26_11_02")
FILES = ("adapter.ort", "cross_kv.ort", "decoder_kv.ort", "encoder.ort",
         "frontend.model.ort", "frontend.weights.ort", "streaming_config.json", "tokenizer.bin")


def installed(models_dir=None):
    path = Path(models_dir or default_models_dir()) / MODEL_PATH
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in FILES)


def download(models_dir=None, progress=None):
    import moonshine_voice as moonshine

    root = Path(models_dir or default_models_dir())
    path, _ = moonshine.get_model_for_language(
        "en", moonshine.ModelArch.MEDIUM_STREAMING, cache_root=root,
        on_progress=(lambda fraction, name: progress(name, fraction)) if progress else None)
    return Path(path)


class MoonshineTranscriber:
    choice = Choice(MODEL, "cpu", "int8")
    description = "Moonshine Medium Streaming on CPU (int8)"
    stand_in_for = ""

    def __init__(self, *, models_dir=None, allow_download=True):
        self.models_dir = Path(models_dir or default_models_dir())
        self.allow_download = allow_download
        self._model = None

    def load(self):
        if self._model is not None:
            return
        import moonshine_voice as moonshine

        path = self.models_dir / MODEL_PATH
        if not installed(self.models_dir):
            if not self.allow_download:
                raise FileNotFoundError("Moonshine is not installed; run localtc setup")
            path = download(self.models_dir)
        # The PTT clip already delimits the utterance. Avoid splitting it with another VAD.
        self._model = moonshine.Transcriber(
            path, moonshine.ModelArch.MEDIUM_STREAMING,
            options={"vad_threshold": "0", "vad_max_segment_duration": "120"})

    def transcribe(self, audio, *, prompt="", hotwords="", language="en"):
        if language != "en":
            raise ValueError("Moonshine Medium supports English only")
        self.load()
        started = time.monotonic()
        # Use the live callsign/station vocabulary. Never feed a previous transcript back.
        self._model.set_keyterms(list(dict.fromkeys(hotwords.split()))[:32] if len(audio) > 3 * SAMPLE_RATE else [])
        result = self._model.transcribe_without_streaming(list(audio), SAMPLE_RATE)
        text = " ".join(line.text.strip() for line in result.lines).strip()
        # Moonshine supplies no comparable confidence probability.
        return SttResult(text, None, 0.0 if text else 1.0,
                         (time.monotonic() - started) * 1000, len(audio) / SAMPLE_RATE)

    def warm_up(self):
        import numpy as np

        started = time.monotonic()
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        return time.monotonic() - started


def create_transcriber(model="auto", **kwargs):
    if model == MODEL:
        return MoonshineTranscriber(models_dir=kwargs.get("models_dir"),
                                    allow_download=kwargs.get("allow_download", True))
    from localtc.stt.whisper import WhisperTranscriber

    return WhisperTranscriber(model, **kwargs)
