"""Kitten uses the same offline voice chain, casts regional speakers and synthesizes at native pace."""

import asyncio
import hashlib
import io

import numpy as np
import pytest

from localtc.app import voice_chain
from localtc.config import Config, load_config
from localtc.tts import kitten
from localtc.tts.accents import ACCENTS
from localtc.tts.library import sample
from localtc.tts.persona import persona_for
from localtc.tts.providers import VoiceChain, check_audio
from localtc.tts.synth import Speech


class Tokenizer:
    def phonemize(self, text, lang):
        return "wɪnd θɹiː eɪt"


class Session:
    def __init__(self):
        self.calls = []

    def run(self, outputs, inputs):
        self.calls.append(inputs)
        return np.ones(24000, dtype=np.float32) * 0.2, np.ones(len(inputs["input_ids"][0]), dtype=np.int64)


def test_native_speed_regional_phonemes_and_blends(tmp_path):
    folder = tmp_path / "kitten"
    folder.mkdir()
    np.savez(folder / "voices_de.npz", jonas=np.ones((20, 256), dtype=np.float32),
             felix=np.ones((20, 256), dtype=np.float32) * 2)
    vocab = {c: i + 20 for i, c in enumerate("vɪnt sʁiːA")}
    session = Session()
    provider = kitten.KittenVoices(tmp_path, rate=1.25, session=session, tokenizer=Tokenizer(), vocab=vocab)
    who = persona_for("Frankfurt Tower", locale="de-DE", sex="M", pace=1.1)
    # The existing German rules devoice the end of 'wind' and replace theta.
    assert provider.phonemes("Wind three eight", who) == "vɪnt sʁiː At"
    speech = check_audio(provider.synthesize("Wind three eight", who), "Wind three eight")
    assert speech.provider == "kitten" and speech.voice.startswith("kitten/de/") and speech.rate == 24000
    assert session.calls[0]["speed"][0] == pytest.approx(1.25 * 1.1 / (1 + who.pitch / 100))
    assert session.calls[0]["style"].shape == (1, 256)
    assert np.allclose(provider._style("kitten/de/jonas+kitten/de/felix", 8), 1.4)


def test_every_regional_pool_has_voices_of_each_sex():
    for accent in ACCENTS:
        _, locale, _ = sample(accent)
        for sex in ("F", "M"):
            pool = kitten.voice_pool(locale, sex)
            assert pool
            for voice in pool:
                _, language, name = voice.split("/")
                assert f"voices_{language}.npz" in kitten.FILES
                assert name in kitten.VOICES[language][0 if sex == "F" else 1].split()


def test_chain_selects_kitten_and_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr("localtc.app.data_dir", lambda: tmp_path)
    config = Config()
    config.tts.provider = "kitten"
    config.tts.voices_dir = str(tmp_path)
    chain = voice_chain(config, object())
    assert [provider.id for provider in chain.providers] == ["kitten", "kokoro", "piper"]
    assert chain.providers[0].ready()
    assert not chain.providers[0].takes(persona_for("Cabin", language="fr"))

    class Fallback:
        id = name = "existing"
        local = True

        def ready(self):
            return ""

        def synthesize(self, text, who):
            return Speech(np.ones(24000, dtype=np.float32) * 0.2, 24000, 1, self.id)

    chain = VoiceChain([chain.providers[0], Fallback()])
    assert chain.speak("cleared to land", persona_for("Tower")).provider == "existing"


def test_kitten_assets_are_downloaded_checked_and_reused(tmp_path, monkeypatch):
    body = b"model data"
    monkeypatch.setattr(kitten, "FILES", {kitten.MODEL: (len(body), hashlib.sha256(body).hexdigest())})
    calls = []

    def fetch(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(body)

    monkeypatch.setattr(kitten.urllib.request, "urlopen", fetch)
    assert not kitten.installed(tmp_path)
    assert kitten.download(tmp_path).read_bytes() == body
    assert kitten.installed(tmp_path)
    kitten.download(tmp_path)
    assert len(calls) == 1
    assert kitten.REVISION in calls[0]
    (tmp_path / "kitten" / kitten.MODEL).unlink()
    monkeypatch.setattr(kitten.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="integrity"):
        kitten.download(tmp_path)
    assert not kitten.installed(tmp_path)
    assert not list((tmp_path / "kitten").glob("*.part"))


def test_settings_keep_kitten_and_offer_download(tmp_path, monkeypatch):
    from localtc.ui.controller import AppController

    monkeypatch.setenv("LOCALTC_SETTINGS", str(tmp_path / "settings.toml"))
    path = tmp_path / "config.toml"
    path.write_text('[tts]\nprovider = "kitten"\nkitten_threads = 2\n', encoding="utf-8")
    cfg = load_config(path)
    cfg.tts.voices_dir = str(tmp_path)
    assert cfg.tts.provider == "kitten" and cfg.tts.kitten_threads == 2
    response = asyncio.run(AppController(cfg, plan_path=tmp_path / "f.json", cache=None).api_tts({}))
    assert response["provider"] == "kitten" and not response["kitten"]["installed"]
    assert response["kitten"]["size_mb"] == kitten.SIZE_MB
