"""The model's configuration. It is stored as `config.json` in the model directory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

INPUT_SAMPLE_RATE = 16_000  # what the recognizer works at; other rates are resampled
# Where the weights live (Hugging Face) and where this code lives (GitHub).
HF_REPO = "giddynaya/Chopstick-v1"
GITHUB_REPO = "GiddyNaya/chopstick"
CONFIG_NAME = "config.json"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant in a live spoken conversation. "
    "Think the question through carefully, then answer in one to three short, "
    "natural spoken sentences. Lead with the answer. Plain words only: no "
    "markdown, lists, emojis or symbols. If you are unsure or did not catch "
    "something, say so briefly and ask."
)


@dataclass
class AsrConfig:
    path: str = "asr"  # folder of Moonshine .ort files, relative to the model directory
    # "tiny-streaming" transcribes while the user is still talking (lowest
    # latency); "tiny" is the classic 27M Moonshine Tiny, run per segment.
    arch: str = "tiny-streaming"
    # Seconds of audio between transcript updates. Lower reacts faster and costs
    # more CPU; it stretches by itself on a device that cannot keep up.
    update_interval: float = 0.1
    # Smoothing window of Moonshine's VAD, at the library default. A shorter
    # window (0.2 s) notices the end of speech about 0.2 s sooner, but it cuts
    # long speech at every short pause and the pieces are recognized badly:
    # words go missing and stray fragments such as "4." appear.
    vad_window: float = 0.5
    vad_threshold: float | None = None  # None = library default


@dataclass
class TurnConfig:
    """Adaptive turn detection: how much silence ends a turn, in seconds since
    the user stopped talking, depending on what they said."""

    hold_question: float = 0.0  # a question or a one-word answer: reply at once
    hold_complete: float = 0.6  # reads as a finished sentence
    hold_neutral: float = 0.75  # can't tell
    hold_incomplete: float = 1.5  # trailing "and", "because", "um", ...
    min_words: int = 1  # ignore empty / noise-only segments
    barge_in_min_chars: int = 4  # recognised text needed to interrupt the reply
    # A reply cut off before this much of it was heard counts as never given,
    # and what the user said before it is joined to what they say next.
    min_heard: float = 0.6


@dataclass
class LlmConfig:
    path: str = "llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    n_ctx: int = 2048
    n_threads: int = 4  # performance cores; more is slower on phones
    n_gpu_layers: int = -1  # all layers on the GPU when there is one, 0 = CPU
    max_tokens: int = 120
    temperature: float = 0.3
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_history_turns: int = 8


@dataclass
class TtsConfig:
    path: str = "tts"  # Phonon checkpoint folder
    quant: str = "q8"
    device: str = "cpu"  # q8 on CPU is the fast path for Phonon
    voice: str | None = None  # a name from tts/voices/; None = "default"
    n_threads: int = 4
    speed: float = 0.0  # negative = faster speech, positive = slower
    # The first chunk is cut early (at a clause) so speech starts sooner.
    first_chunk_min_chars: int = 24
    chunk_max_chars: int = 220
    # In a live stream, synthesis (~40x faster than speech) stays only this far
    # ahead of playback, so an interrupted reply wastes no work and the model
    # knows how much of it was heard.
    lookahead: float = 1.0


@dataclass
class Config:
    model_type: str = "chopstick"
    version: str = "1"
    language: str = "en"
    asr: AsrConfig = field(default_factory=AsrConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)

    @classmethod
    def load(cls, model_dir: str | Path) -> "Config":
        raw = json.loads((Path(model_dir) / CONFIG_NAME).read_text())
        cfg = cls()
        for section in ("asr", "turn", "llm", "tts"):
            target = getattr(cfg, section)
            known = {f.name for f in fields(target)}
            for key, value in raw.get(section, {}).items():
                if key in known:
                    setattr(target, key, value)
        return cfg

    def save(self, model_dir: str | Path) -> None:
        (Path(model_dir) / CONFIG_NAME).write_text(json.dumps(asdict(self), indent=2) + "\n")
