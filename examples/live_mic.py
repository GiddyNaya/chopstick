"""Talk to the model through this computer's microphone and speakers.

    pip install sounddevice
    python examples/live_mic.py [--barge-in]

This is a usage example of `model.stream()`, not part of the model. Without
--barge-in the microphone is ignored while the model speaks, because a laptop
has no echo cancellation and the model would hear itself. With headphones,
--barge-in lets you talk over it.
"""

import queue
import sys
import threading
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chopstick import Chopstick  # noqa: E402

barge_in = "--barge-in" in sys.argv
model = Chopstick.from_pretrained()

playing: deque[np.ndarray] = deque()
lock = threading.Lock()


def play(out, frames, _time, _status) -> None:
    filled = 0
    with lock:
        while filled < frames and playing:
            head = playing[0]
            n = min(len(head), frames - filled)
            out[filled : filled + n, 0] = head[:n]
            filled += n
            if n == len(head):
                playing.popleft()
            else:
                playing[0] = head[n:]
    out[filled:, 0] = 0.0


mic: queue.Queue[np.ndarray] = queue.Queue()
rate = model.input_sample_rate

with (
    model.stream() as stream,
    sd.OutputStream(samplerate=model.output_sample_rate, channels=1, dtype="float32", callback=play),
    sd.InputStream(
        samplerate=rate,
        channels=1,
        dtype="float32",
        blocksize=rate // 30,
        callback=lambda data, *_: mic.put(data[:, 0].copy()),
    ),
):

    def listen() -> None:
        while True:
            pcm = mic.get()
            if not barge_in and (stream.is_responding or playing):
                pcm = np.zeros_like(pcm)
            stream.send(pcm, rate)

    threading.Thread(target=listen, daemon=True).start()
    print("Listening. Ctrl+C to quit.\n")
    try:
        for event in stream:
            if event.kind == "audio":
                with lock:
                    playing.append(event.audio)
            elif event.kind == "interrupted":
                with lock:
                    playing.clear()
            elif event.kind == "user":
                print(f"You: {event.text}\nModel: ", end="", flush=True)
            elif event.kind == "text":
                print(event.text, end="", flush=True)
            elif event.kind == "done":
                print(f"\n  (first audio {event.data['timings_ms']['first_audio']} ms after you stopped)\n")
    except KeyboardInterrupt:
        print("\nBye.")
