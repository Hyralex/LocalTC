"""KittenTTS 2 Mini's Apache-2.0 multilingual model, run locally with ONNX Runtime.

The int8 graph takes IPA tokens, a length-dependent speaker embedding and speech speed.
LocalTC already has an English phonemizer and regional pronunciation rules, so it can
use the public model and voice packs directly, without the KittenML PyTorch stack.
"""

import hashlib
import json
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from localtc.dsp.radio import resample
from localtc.tts.accents import ACCENTS, accent_for, accented
from localtc.tts.kokoro import correct_places
from localtc.tts.library import parts
from localtc.tts.persona import Casting, Persona
from localtc.tts.providers import TtsError
from localtc.tts.synth import Speech

REVISION = "8e89ae2a718ee4bb893c67d67657e520e6112faf"
RELEASE = f"https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/{REVISION}/"
MODEL = "kitten_tts_2_mini.onnx"
SAMPLE_RATE = 24000
MAX_PHONEMES = 350
FILES = {
    MODEL: (82711386, "fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2"),
    "vocab.json": (1324, "b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851"),
    "voices_da.npz": (1567468, "a4d191e87175519bab110aed747ccdb48586455b9c4896aa74c2d269766d8eef"),
    "voices_de.npz": (6792294, "b33f8c44a7f3968ed53aca31666bed9110d5ab0023a75dc69125f3e3218e9a9d"),
    "voices_en.npz": (5747328, "5c18573d075f53f6f218c2056dfc84ad10e976e81e23d55e5a7a6adc6e9135a4"),
    "voices_es.npz": (6792300, "3de943ddab5eeced04a42c732d39152802df01fd94f194181a7bc5bd60d52c3b"),
    "voices_fi.npz": (2612426, "7764dec2e1e21cae23d623e9b9ccb5d15122f1fbbc582e40fbd57c53e3ce2c73"),
    "voices_fr.npz": (4179894, "df2f679a9b3b73b6b3cf14003a782804db1a22985f68f3912859598249dcd79e"),
    "voices_hi.npz": (2089954, "ce6d14445f10b16347daa9385f411d87f8cc73d989f5467c0fd975abdf906329"),
    "voices_it.npz": (6792298, "1c9d98962dd50e240450d5316a1ad80f32d67f9b2919c9419422359d1c4333d6"),
    "voices_ja.npz": (2612432, "17293773d30660c39120541586451aa66c0a8e8b58590e38381e22dc1bf6d271"),
    "voices_ko.npz": (1567476, "d3d5295000153ad90f7a321769cd4647b8db42612feaf6e3d6e765f1c35b9daf"),
    "voices_nl.npz": (2612428, "d1862bfe3554d1c47d22dc44ed943335ba695cbbe6d5324a129365fadf22238d"),
    "voices_pt.npz": (6792306, "83dc34bca3e2c454548d8d63cda7830aa22748cc1a0643fa5bdac445fe8f4f57"),
    "voices_ru.npz": (6792308, "f998f1fce7b19a0714c47b99aaaa06c8ab94be13e1dfb3acf8a6a6c2b97a05f2"),
    "voices_sv.npz": (1567468, "73c6b92a0be1c970bd0334b0099a57354057930c40911d17c6dfc0347c6b1cba"),
    "voices_sw.npz": (2089952, "809450b8dc88cae0e042ad935c1e5751b9a2448a2251c51f29285cc6d3f46e09"),
    "voices_tr.npz": (1044986, "d2af4c7636381c26ad3252002021cbacef130b401e45ed5d4ee079f901b61920"),
}
SIZE_MB = round(sum(size for size, _ in FILES.values()) / 2**20)

# Native voice packs, female and male. The language's own voices precede English
# substitutes when a pack has no voice of the requested sex.
VOICES = {
    "en": ("martha diana eleanor serena iris grace edith", "max danny vincent otis"),
    "de": ("lena greta", "jonas felix"),
    "es": ("lucia carmen", "javier diego"),
    "fr": ("camille chloe manon", "antoine louis julien mathis etienne"),
    "it": ("giulia chiara", "marco luca"),
    "pt": ("beatriz camila", "rafael thiago"),
    "ru": ("anastasia natasha", "dmitri ivan"),
    "hi": ("priya ananya", "arjun vikram"),
    "da": ("freja", "mads rasmus"),
    "fi": ("aino helmi", "eero juho ville"),
    "ja": ("yuki sakura haruka aoi", "haruto"),
    "ko": ("seoyeon", "minjun jihoon"),
    "nl": ("sanne fenna", "daan bram joris"),
    "sv": ("astrid elsa", "oskar"),
    "sw": ("zawadi neema", "baraka juma"),
    "tr": ("elif zeynep", ""),
}

# The English phonemizer emits IPA; Kitten's training uses single tokens for these
# diphthongs and affricates. Accent rules must see the expanded IPA first.
PHONES = {"aɪ": "I", "aʊ": "W", "eɪ": "A", "oʊ": "O", "əʊ": "Q", "ɔɪ": "Y",
          "dʒ": "ʤ", "tʃ": "ʧ", "ɚ": "əɹ", "ɝ": "ɜɹ"}


def available() -> str:
    try:
        import onnxruntime  # noqa: F401
        from kokoro_onnx.tokenizer import Tokenizer  # noqa: F401
    except ImportError:
        return "the ONNX voice runtime isn't installed (run Install LocalTC again)"
    return ""


def installed(voices_dir: Path) -> bool:
    folder = voices_dir / "kitten"
    return all((folder / name).is_file() and (folder / name).stat().st_size == size
               for name, (size, _) in FILES.items())


def download(voices_dir: Path, progress=None) -> Path:
    """Download the pinned graph, vocabulary and regional packs; publish only checked files."""
    folder = voices_dir / "kitten"
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(size for size, _ in FILES.values())
    completed = 0
    for name, (size, digest) in FILES.items():
        target = folder / name
        if target.is_file() and target.stat().st_size == size:
            completed += size
            continue
        request = urllib.request.Request(RELEASE + name, headers={"User-Agent": "LocalTC (+https://localtc.tech)"})
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as staging:
            part = Path(staging.name)
        try:
            checksum = hashlib.sha256()
            received = 0
            with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as output:
                while chunk := response.read(1 << 20):
                    output.write(chunk)
                    checksum.update(chunk)
                    received += len(chunk)
                    if progress:
                        progress(f"Downloading KittenTTS ({name}) ...", (completed + received) / total)
            if received != size or checksum.hexdigest() != digest:
                raise ValueError(f"KittenTTS download failed its integrity check: {name}")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        completed += size
    return folder / MODEL


def voice_pool(locale: str, sex: str) -> list[str]:
    accent = accent_for(locale) or ACCENTS["us"]
    language = "da" if locale.lower().split("-")[0] == "da" else accent.language
    language = language if language in VOICES else "en"
    index = 0 if sex == "F" else 1
    names = VOICES[language][index].split()
    if not names:
        language, names = "en", VOICES["en"][index].split()
    return [f"kitten/{language}/{name}" for name in names]


def phone_chunks(phonemes: str) -> list[str]:
    chunks = []
    while len(phonemes) > MAX_PHONEMES:
        end = phonemes.rfind(" ", 0, MAX_PHONEMES)
        end = end if end > 0 else MAX_PHONEMES
        chunks.append(phonemes[:end])
        phonemes = phonemes[end:].strip()
    if phonemes:
        chunks.append(phonemes)
    return chunks


class KittenVoices:
    id = "kitten"
    name = "KittenTTS 2 Mini"
    local = True

    def __init__(self, voices_dir: Path, *, rate: float = 1.15, threads: int = 4,
                 session: Any = None, tokenizer: Any = None, vocab: dict | None = None) -> None:
        self.voices_dir, self.rate, self.threads = voices_dir, rate, threads
        self.session, self.tokenizer, self.vocab = session, tokenizer, vocab
        self.casting = Casting()
        self._packs: dict[str, dict[str, np.ndarray]] = {}
        self._read: dict[tuple[str, str], str] = {}
        self.error = ""

    def ready(self) -> str:
        if self.session is not None:
            return ""
        if self.error:
            return self.error
        if why := available():
            return why
        return "" if installed(self.voices_dir) else "KittenTTS isn't downloaded (Settings > Voices)"

    def load(self) -> None:
        if self.session is not None:
            return
        import onnxruntime as ort
        from kokoro_onnx.tokenizer import Tokenizer

        folder = self.voices_dir / "kitten"
        options = ort.SessionOptions()
        if self.threads:
            options.intra_op_num_threads = self.threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            self.vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
            self.tokenizer = Tokenizer(vocab=self.vocab)
            self.session = ort.InferenceSession(str(folder / MODEL), options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            self.error = f"KittenTTS didn't load: {type(exc).__name__}: {exc}"
            raise

    @staticmethod
    def takes(persona: Persona) -> bool:
        """The regional English voices; the existing language providers handle other languages."""
        return not persona.foreign

    def voice_for(self, persona: Persona) -> str:
        pool = voice_pool(persona.locale, persona.sex)
        if persona.role == "chatter":
            pool += voice_pool(persona.locale, "F" if persona.sex == "M" else "M")
        return self.casting.cast(persona, pool)

    def phonemes(self, text: str, persona: Persona) -> str:
        accent = accent_for(persona.locale) or ACCENTS["us"]
        lang = f"en-{accent.english}"
        phones = self.tokenizer.phonemize(text, lang)
        phones = accented(correct_places(text, phones, lang, self.tokenizer, self._read), accent)
        for old, new in PHONES.items():
            phones = phones.replace(old, new)
        return phones

    def _style(self, voice: str, length: int) -> np.ndarray:
        result = []
        for name, share in parts(voice):
            _, language, key = name.split("/")
            if language not in self._packs:
                with np.load(self.voices_dir / "kitten" / f"voices_{language}.npz") as pack:
                    self._packs[language] = {k: pack[k].astype(np.float32) for k in pack.files}
            pack = self._packs[language][key]
            result.append(pack[min(length - 1, len(pack) - 1)] * share)
        return np.sum(result, axis=0, dtype=np.float32)[None]

    def _chunk(self, phones: str, voice: str, speed: float, first: bool) -> np.ndarray:
        tokens = [0, *(self.vocab[c] for c in phones if c in self.vocab), 10, 0]
        audio, duration = self.session.run(None, {
            "input_ids": np.array([tokens], dtype=np.int64),
            "style": self._style(voice, len(tokens)),
            "speed": np.array([speed], dtype=np.float32),
        })
        audio = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1, 1)
        # The final token holds silence. Keep the first chunk's onset and remove
        # redundant silence at internal joins, with a short fade on either side.
        duration = np.asarray(duration).reshape(-1)
        samples = max(1, round(len(audio) / max(int(duration.sum()), 1)))
        lead = 0 if first else max(0, int(duration[0]) - 1) * samples
        trail = max(0, int(duration[-1]) - 1) * samples
        if lead + trail + samples < len(audio):
            audio = audio[lead:len(audio) - trail if trail else None]
        fade = min(120, len(audio) // 8)
        if fade:
            audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return audio

    def synthesize(self, text: str, persona: Persona) -> Speech:
        if not self.takes(persona):
            raise TtsError("unavailable", "KittenTTS is configured for regional English")
        if why := self.ready():
            raise TtsError("unavailable", why)
        self.load()
        started = time.monotonic()
        voice = self.voice_for(persona)
        pitch = 1 + persona.pitch / 100
        speed = float(np.clip(self.rate * persona.pace / pitch, 0.6, 1.8))
        chunks = phone_chunks(self.phonemes(text, persona))
        if not chunks:
            raise TtsError("invalid_audio", "no phonemes")
        gap = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
        audio = []
        for i, chunk in enumerate(chunks):
            if i:
                audio.append(gap)
            audio.append(self._chunk(chunk, voice, speed, i == 0))
        wave = np.concatenate(audio)
        if pitch != 1 and len(wave) > 1:
            wave = resample(wave, SAMPLE_RATE, SAMPLE_RATE / pitch)
        return Speech(wave, SAMPLE_RATE, (time.monotonic() - started) * 1000, self.id, voice)
