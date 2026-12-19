"""Chopstick v1: speech in, speech out.

    model = Chopstick.from_pretrained()   # downloads the weights from Hugging Face once

    # One utterance in, one spoken reply out.
    out = model.generate(audio, sample_rate=16000)
    out.audio, out.sample_rate, out.text

    # Live, full duplex: push audio as it arrives, pull audio as it is made.
    with model.stream() as stream:
        stream.send(chunk, 16000)
        for event in stream: ...

Inside, three quantized networks run as one streaming pipeline:

    Moonshine Small (speech -> text, VAD) -> adaptive turn detection
      -> Llama 3.2 1B (reasoning) -> Phonon 31m (text -> speech)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .asr import Recognizer
from .config import HF_REPO, INPUT_SAMPLE_RATE, Config
from .llm import Reasoner
from .tts import Speaker, SpeechChunker


@dataclass
class Output:
    """The result of `generate()`."""

    audio: np.ndarray  # mono float32 in [-1, 1]
    sample_rate: int
    text: str  # what the model said
    user_text: str  # what it heard
    history: list[dict]  # pass back in to continue the conversation
    timings_ms: dict[str, int] = field(default_factory=dict)


class Chopstick:
    input_sample_rate = INPUT_SAMPLE_RATE  # preferred; any rate is accepted and resampled

    def __init__(self, model_dir: str | Path, config: Config | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.config = config or Config.load(self.model_dir)
        self.load_times: dict[str, float] = {}

        t = time.perf_counter()
        self.asr = Recognizer(self.config.asr, self.model_dir)
        self.load_times["asr"] = time.perf_counter() - t

        t = time.perf_counter()
        self.llm = Reasoner(self.config.llm, self.model_dir)
        self.llm.warm_up()
        self.load_times["llm"] = time.perf_counter() - t

        t = time.perf_counter()
        self.tts = Speaker(self.config.tts, self.model_dir)
        self.tts.warm_up()
        self.load_times["tts"] = time.perf_counter() - t

        self.output_sample_rate: int = self.tts.sample_rate
        # Names accepted by `voice=`; all of them ship in the model folder.
        self.voices: list[str] = self.tts.voices

    @classmethod
    def from_pretrained(cls, model_dir: str | Path | None = None, **overrides) -> "Chopstick":
        """Load from a local folder or a Hugging Face repo id ("owner/name").

        With no argument, the weights come from a source checkout that has them
        (`asr/`, `llm/` and `tts/` beside the code), and otherwise from the
        model's Hugging Face repository, downloaded once and cached.

        Overrides use `section__field`, for example `llm__n_gpu_layers=0`,
        `tts__voice="Zoey"`, `llm__system_prompt="..."`."""
        if model_dir is None:
            checkout = Path(__file__).resolve().parent.parent
            has_weights = all((checkout / part).is_dir() for part in ("asr", "llm", "tts"))
            model_dir = checkout if has_weights and (checkout / "config.json").exists() else HF_REPO
        if not Path(model_dir).is_dir():
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(
                str(model_dir), allow_patterns=["config.json", "asr/*", "llm/*", "tts/*"]
            )
        config = Config.load(model_dir)
        for key, value in overrides.items():
            section, _, name = key.partition("__")
            target = getattr(config, section, None)
            if target is None or not hasattr(target, name):
                raise TypeError(f"unknown option {key!r}; use section__field, e.g. llm__max_tokens")
            setattr(target, name, value)
        return cls(model_dir, config)

    # -------------------------------------------------------------- one-shot

    def voice_info(self) -> list[dict]:
        """Name, accent, gender and a one-line description of each bundled voice."""
        listing = self.model_dir / self.config.tts.path / "voices.json"
        return json.loads(listing.read_text()) if listing.exists() else []

    def generate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        history: list[dict] | None = None,
        voice: str | None = None,
    ) -> Output:
        """Answer one spoken utterance with one spoken reply."""
        parts = list(self.generate_stream(audio, sample_rate, history, voice))
        final = parts[-1]
        return final

    def generate_stream(
        self,
        audio: np.ndarray,
        sample_rate: int,
        history: list[dict] | None = None,
        voice: str | None = None,
    ) -> Iterator[np.ndarray | Output]:
        """Like `generate`, but yields reply audio chunk by chunk as it is
        synthesized, and the complete `Output` last."""
        voice = self.tts.check_voice(voice)
        history = list(history or [])
        t0 = time.perf_counter()
        user_text = self.asr.transcribe(_mono(audio), sample_rate)
        timings = {"asr": _ms(t0)}

        pcm: list[np.ndarray] = []
        text = ""
        if user_text:
            chunker = SpeechChunker(
                self.config.tts.first_chunk_min_chars, self.config.tts.chunk_max_chars
            )

            def speak(pieces: list[str]) -> Iterator[np.ndarray]:
                for piece in pieces:
                    for chunk in self.tts.stream(piece, voice=voice):
                        timings.setdefault("first_audio", _ms(t0))
                        pcm.append(chunk)
                        yield chunk

            for delta in self.llm.stream(self.llm.messages(history, user_text)):
                timings.setdefault("first_token", _ms(t0))
                text += delta
                yield from speak(chunker.push(delta))
            yield from speak(chunker.flush())
            history += [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": text.strip()},
            ]
        timings["total"] = _ms(t0)
        yield Output(
            audio=np.concatenate(pcm) if pcm else np.zeros(0, dtype=np.float32),
            sample_rate=self.output_sample_rate,
            text=text.strip(),
            user_text=user_text,
            history=history,
            timings_ms=timings,
        )

    # ------------------------------------------------------------- streaming

    def stream(
        self, on_event: Callable | None = None, realtime: bool = True, voice: str | None = None
    ):
        """Open a live conversation. Any number can be open at once; they share
        the loaded networks. See `chopstick.stream.Stream`."""
        from .stream import Stream

        return Stream(self, on_event=on_event, realtime=realtime, voice=voice)

    def close(self) -> None:
        self.asr.close()


def _mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)
