"""One spoken question in, one spoken answer out.

    python examples/generate.py question.wav answer.wav
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chopstick import Chopstick, read_wav, write_wav  # noqa: E402

question, answer = sys.argv[1], sys.argv[2]
model = Chopstick.from_pretrained()

audio, sample_rate = read_wav(question)
out = model.generate(audio, sample_rate)

write_wav(answer, out.audio, out.sample_rate)
print("heard:", out.user_text)
print("said: ", out.text)
print("timings (ms):", out.timings_ms)
