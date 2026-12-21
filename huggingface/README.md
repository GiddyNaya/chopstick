---
language: en
pipeline_tag: audio-to-audio
license: other
license_name: mixed-see-notice
license_link: https://huggingface.co/giddynaya/Chopstick-v1/blob/main/NOTICE
tags:
  - speech-to-speech
  - voice-assistant
  - on-device
  - streaming
  - quantized
  - moonshine
  - lfm2
  - phonon
base_model:
  - LiquidAI/LFM2.5-1.2B-Instruct
  - gradium/phonon-31m-en
---

# Chopstick v1

Chopstick v1 is an ultrafast, real-time speech-to-speech model: spoken English in, spoken English out, with a reasoning
step in between. It is built to run on-device on consumer hardware such as mobile phones, so every
part is quantized and streams.

## The Chopstick models

| | Chopstick v1 | Chopstick v1 Large |
|---|---|---|
| How it listens | Moonshine Tiny turns speech into text | LFM3-Audio 2B hears the speech directly |
| What writes the reply | LFM2.5 1.2B | LFM3-Audio 2B |
| What speaks it | Phonon 31m, 42 English voices | Phonon 31m, 42 English voices |
| Size | 852 MB | 1.4 GB |
| Runs on | Python, iOS, Android, and in the browser | Python on a computer |
| Languages | English | English conversation; recognition, translation and its own voice in 19 languages |
| Also does | | Tool calling, questions about a recording, reasoning before an answer |
| First audio after a question, Apple M1 Max | 560–830 ms | about 840 ms |
| Code | [GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick) | [GiddyNaya/chopstick-large](https://github.com/GiddyNaya/chopstick-large) |
| Weights | [giddynaya/Chopstick-v1](https://huggingface.co/giddynaya/Chopstick-v1) | [giddynaya/Chopstick-v1-Large](https://huggingface.co/giddynaya/Chopstick-v1-Large) |

It is a **cascade packaged as one model**, not a single neural network. Three networks run as one
pipeline behind one `from_pretrained` / `generate` / `stream` interface:

| Stage | Network | Format | Size |
|---|---|---|---|
| Speech → text, voice activity | Moonshine Tiny (streaming) | 8-bit quantized `.ort` | 45 MB |
| Turn detection | adaptive, rule-based, on Moonshine's output | no weights | 0 |
| Reasoning | Liquid AI LFM2.5 1.2B Instruct | `Q4_K_M` GGUF | 731 MB |
| Text → speech | Gradium Phonon 31m, with all 42 English voices | `q8` GGUF | 75 MB |

Total 852 MB. Input: mono audio at any sample rate (16 kHz preferred). Output: mono 24 kHz.

**Try it in your browser (experimental):** the
[Chopstick v1 Space](https://huggingface.co/spaces/giddynaya/Chopstick-v1) runs the whole pipeline in a browser tab on WebGPU, with nothing sent to
a server. It downloads 850 MB the first time; use Chrome or Edge on a computer. The web demo is
experimental: it uses browser builds of the networks and behaves a little differently from the
model described here.

## Demo conversation

<!-- demo:start -->
<video controls preload="metadata" width="100%" poster="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/demo_duo_2_cover.jpg" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/demo_duo_2.mp4"></video>
<!-- demo:end -->

## Use

The code is on GitHub: [GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick).
This repository holds the weights, which the code downloads on first use.

```bash
pip install git+https://github.com/GiddyNaya/chopstick
```

```python
from chopstick import Chopstick, read_wav, write_wav

model = Chopstick.from_pretrained("giddynaya/Chopstick-v1")
```

### One utterance in, one reply out

```python
audio, sample_rate = read_wav("question.wav")
out = model.generate(audio, sample_rate)

write_wav("answer.wav", out.audio, out.sample_rate)
print(out.user_text, "->", out.text)

# Continue the conversation
out = model.generate(next_audio, sample_rate, history=out.history)
```

`model.generate_stream(...)` yields the reply's audio chunk by chunk while it is being
synthesized, then the full result.

### Live, full duplex

Push audio as it arrives. The model decides when the speaker's turn is over, starts replying
while it is still thinking, and stops if it is talked over.

```python
with model.stream() as stream:
    # capture thread:   stream.send(chunk, 16000)
    for event in stream:
        if event.kind == "audio":          # a piece of the spoken reply
            play(event.audio)              # float32 at model.output_sample_rate
        elif event.kind == "interrupted":  # the user talked over it
            drop_queued_audio()
        elif event.kind == "user":         # what it heard
            print(event.text)
```

Other events: `speech_start`, `partial` (live transcript), `text` (reply text as written), `done`
(with timings). The GitHub repository has a complete microphone-and-speaker example and a browser
demo.

### Voices

All 42 English Phonon voices are included in `tts/voices/`, so choosing one needs no download:
15 American and 15 British voices, and 12 characters. The default voice is Reuben.
Every voice is listed with a sample clip under [Voice samples](#voice-samples).

```python
model.voices                       # ['Alfie', 'Azgorath', 'Brooklyn', ...]
model.voice_info()                 # name, accent, gender and a description of each

out = model.generate(audio, sample_rate, voice="Zoey")
stream = model.stream(voice="Hugh")
stream.voice = "Maeve"             # change mid-conversation
```

Set the model-wide default with `tts__voice="Zoey"` at load time, or `voice` under `tts` in
`config.json`.

### Options

Anything in `config.json` can be overridden at load time as `section__field`:

```python
model = Chopstick.from_pretrained(
    "giddynaya/Chopstick-v1",
    llm__n_gpu_layers=0,                 # CPU only
    llm__system_prompt="You are a cooking assistant. Answer in one or two spoken sentences.",
    tts__speed=-0.2,                     # speak faster
    turn__hold_complete=1.5,             # wait longer after a finished sentence
)
```

## Voice samples

<!-- voices:start -->
42 voices available. See [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en) for more details.

**American (15)**

| Voice | Gender | Description | Sample |
|---|---|---|---|
| Zoey | female | Playful, upbeat and Gen Z energy voice with a standard American accent. Perfect for engaging conversations! | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/zoey.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/zoey.wav) |
| Juniper | female | Cheerful presence with real resonance under it, personable when the copy turns intimate and decisive on the final line. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/juniper.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/juniper.wav) |
| Everly | female | Rounded, soft-edged tone with gentle lift at the end of phrases and an easy, relaxed delivery. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/everly.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/everly.wav) |
| Harper | female | Modern, confident and friendly voice with a standard American accent. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/harper.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/harper.wav) |
| Hadley | female | Settled, even-toned and genuinely kind, with crisp consonants that hold up over a handset. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/hadley.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/hadley.wav) |
| Delia | female | Low, grounded and quick to the point, with a sincerity that keeps an apology honest. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/delia.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/delia.wav) |
| Easton | male | Punchy and close in, with crisp consonant attack that cuts through a music bed and pitch that lifts across each line. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/easton.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/easton.wav) |
| Micah | male | Buoyant and high in energy, with a playful lift at the ends of phrases and clean attack that survives a loud mix. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/micah.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/micah.wav) |
| Trevor | male | Buoyant energy over a resonant mid-low core, phrases landing softly and consonants cutting through a handset. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/trevor.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/trevor.wav) |
| Russell | male | A high-energy American adult voice that pushes and encourages with the intensity of someone who genuinely believes in you. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/russell.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/russell.wav) |
| Preston | male | Trim, focused delivery with clean edges on every consonant and a steady, low-set core that carries through phone bandwidth. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/preston.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/preston.wav) |
| Miles | male | Resonant and decisive, with genuine dynamic range, dropping right down for one clause then driving back up. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/miles.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/miles.wav) |
| Sterling | male | A warm energetic American adult voice with theatrical flair that makes every sentence feel like the start of something big. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/sterling.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/sterling.wav) |
| Marlowe | female | A bubbly, warm young American voice full of girly charm and a laugh under every word, ideal for friendly support and assistant chats. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/marlowe.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/marlowe.wav) |
| Brooklyn | female | A warm, effusive young American voice with girly charm and contagious laughter, greeting customers and making everyone feel at home. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/brooklyn.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/brooklyn.wav) |

**British (15)**

| Voice | Gender | Description | Sample |
|---|---|---|---|
| Maeve | female | A sparky, attentive British English adult voice that gets to the point with a smile. Ideal for fast, efficient customer support and helpful voice assistants. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/maeve.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/maeve.wav) |
| Freya | female | A young British voice, glossy and confident with fast, girly chatter and bubbly sparkle, perfect for a friendly receptionist or assistant. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/freya.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/freya.wav) |
| Pippa | female | A confident, upbeat British English adult voice with infectious energy. Perfect for proactive assistants and motivating customer success calls. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/pippa.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/pippa.wav) |
| Elodie-Rose | female | A young British voice with sharp, enthusiastic energy and crisp articulation, sparky and to the point for customer support and care. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/elodie-rose.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/elodie-rose.wav) |
| Imogen | female | A bubbly, friendly British English adult voice that puts callers instantly at ease. Great for onboarding assistants and warm concierge interactions. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/imogen.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/imogen.wav) |
| Lottie | female | Sparky and to the point, high forward energy with clean edges on the consonants and the range to drop low for one line then climb back. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/lottie.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/lottie.wav) |
| Alfie | male | Punchy and forward, with crisp consonant attack and a pitch that lifts across a line, sitting high over a music bed. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/alfie.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/alfie.wav) |
| Hugh | male | Soft and close, airy in texture, with lively pitch movement and an attentive, sincere delivery. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/hugh.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/hugh.wav) |
| Edwin | male | Efficient and firm, sincere in attention, with tidy articulation that holds up at phone bandwidth. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/edwin.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/edwin.wav) |
| Spencer | male | Light and airy, sitting a touch higher, with crisp consonants and a slow, patient delivery. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/spencer.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/spencer.wav) |
| Toby | male | A sparky, attentive British English adult voice that gets to the point with a smile. Ideal for fast, efficient customer support and helpful voice assistants. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/toby.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/toby.wav) |
| Teddy | male | Sparky and close in, quick off the mark, with firm consonants and the range to drop right down for a clause then come back up. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/teddy.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/teddy.wav) |
| Bryony | female | Full, rich mid-range tones, softly relaxed and spoken close to the mic, moving briskly with light pitch play. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/bryony.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/bryony.wav) |
| Reuben | male | A confident, upbeat British English adult voice with infectious energy. Perfect for proactive assistants and motivating customer success calls. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/reuben.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/reuben.wav) |
| Tilly | female | A bright, welcoming British English adult voice with the warmth of a great receptionist. Perfect for greeting customers and friendly front-line support. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/tilly.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/tilly.wav) |

**Characters (12)**

| Voice | Gender | Description | Sample |
|---|---|---|---|
| Captain Silas Blackwater | — | An old British pirate captain from the West Country, around sixty. Deep, gravelly and booming, rolling his Rs, salt-cracked from decades of shouting over gales. Roguish and hearty, with a wicked chuckle under every boast. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/captain-silas-blackwater.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/captain-silas-blackwater.wav) |
| Morwenna of the Deep | — | A sultry, seductive woman in her thirties. Low, husky alto, close to the microphone and almost whispered, slow and languid, purring, with a warm knowing smile in every word. Intimate, flirtatious and teasing, like a late-night torch singer luring someone closer, with a hint of danger underneath. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/morwenna-of-the-deep.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/morwenna-of-the-deep.wav) |
| Old Mortlake | — | An elderly gravedigger in a Victorian churchyard. Low, raspy and half whispered, melancholic, with heavy pauses that let every word settle like dirt on a coffin lid. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/old-mortlake.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/old-mortlake.wav) |
| Azgorath | — | An enormous ancient demon. A cavernous, impossibly deep bass voice that rumbles like stone grinding in a crypt, with a dry rasping edge and a faint hiss on every s. Calm, slow and amused, never shouting, every syllable set down deliberately, menace held under perfect control. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/azgorath.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/azgorath.wav) |
| Fennick the Young Elf | — | A curious, kind-hearted elf boy of about ten. A natural child's voice in a warm, soft middle range, never squeaky or shrill, earnest and wide-eyed, a little breathless with excitement, speaking quickly when amazed. Clean, close studio recording with no background noise or hiss. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/fennick-the-young-elf.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/fennick-the-young-elf.wav) |
| The Thing Under the Stairs | — | A monstrous creature lurking in the dark. Gravelly, breathy and pitched near the floor, a threatening growl that stays quiet to stay frightening, with a slow mocking sneer. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/the-thing-under-the-stairs.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/the-thing-under-the-stairs.wav) |
| Vyrmathrax the Ancient | — | An ancient dragon, thousands of years old. Very low and resonant, deep chest weight with gravel at the bottom of the register, slow and controlled with long pauses, dry and offhand, with the flat calm of something far too old to be impressed. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/vyrmathrax-the-ancient.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/vyrmathrax-the-ancient.wav) |
| Grub the Ogre | — | A big, good-natured ogre who lives under a bridge. Gruff and grainy, rumbling low end, heavy chest resonance, slow lumbering rhythm with loose rounded words, and warm humour sitting just under the grumble. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/grub-the-ogre.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/grub-the-ogre.wav) |
| Master Aldric | — | A wise old British wizard, around eighty. Rich and resonant with an aged grain, warm and kindly, deliberate pace with weighted pauses before the words that matter, able to rise into a ringing incantation. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/master-aldric.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/master-aldric.wav) |
| The Snow Queen | — | A regal, cold-hearted queen of ice. A cool, crystalline mezzo voice, poised and elegant, precise articulation, unhurried and quietly commanding, with an enigmatic chill and a faint smile that never warms. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/the-snow-queen.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/the-snow-queen.wav) |
| Sir Bramwell | — | A brave but pompous English knight, middle-aged. Booming, plummy and theatrical, full of puffed-up self-importance, rolling grand phrases, with a comic wobble of nerves showing through the bravado. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/sir-bramwell.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/sir-bramwell.wav) |
| Fairy Godmother | — | A kind fairy godmother, an older woman in her sixties. A low, warm, velvety alto voice, cosy and grandmotherly, unhurried and soothing, with a soft rich chuckle and a twinkle in every word. Gentle and reassuring, never high, never thin. | <audio controls preload="none" src="https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/fairy-godmother.wav"></audio> [▶ Play](https://huggingface.co/giddynaya/Chopstick-v1/resolve/main/samples/voices/fairy-godmother.wav) |

<!-- voices:end -->

## Speed

Apple M1 Max. "First audio" is measured from the moment the user stops talking.

| | LLM on GPU (Metal) | LLM on CPU, 4 threads |
|---|---|---|
| Live stream, after a question | 560–830 ms | 670–890 ms, one at 1.7 s |
| Live stream, after a statement | 870–920 ms | 970–1390 ms |
| `generate()` on a recorded question, first audio | 115–215 ms | — |
| LLM | ~110 tokens/s | ~70 tokens/s |

In a live stream, about 250–330 ms of the wait is the voice-activity detector making sure speech
has stopped; the LLM's first token takes 90–200 ms and Phonon's first frame about 50 ms more.
Phonon synthesizes ~40x faster than real time and Moonshine uses about 10% of one core while
listening. Peak memory with everything loaded is about 1.2 GB (1.9 GB with the language model on the CPU).

These are laptop measurements. On a mid-range Android phone (realme C75, MediaTek MT6769) the
language model runs at about 7 tokens/s, starts writing a reply about 0.75 s after the question,
and the first audio comes 1.4–4.1 s after a typed question, by the length of the reply's first sentence.

## Turn detection

Moonshine's voice-activity detector reports pauses. Whether a pause ends the turn is decided from
what was said, as silence since the speaker stopped:

| The turn so far… | Example | Reply after |
|---|---|---|
| is a question or one-word answer | "What time is it?" · "Yes." | as soon as the pause is detected (~0.25 s) |
| reads as a finished sentence | "Tell me a joke." | 0.6 s |
| is unclear | "the red one" | 0.75 s |
| is mid-thought | "I'd like to book a flight to" · "um" | 1.5 s |

Speech that resumes inside the wait joins the same turn. A reply that is talked over stops; if
less than 0.6 s of it was heard, it is discarded and both parts of what the user said become one
turn. The conversation history keeps only what was actually heard.

## Running on a phone

The pipeline is ported to Swift (iOS and macOS) and Kotlin (Android) in the
[GitHub repository](https://github.com/GiddyNaya/chopstick), on top of each network's native
mobile runtime. Both ports pass their unit tests and have run the real networks end to end: the
Swift port on an Apple silicon Mac, the Kotlin port on an Android phone (realme C75, RMX3941,
Android 14). The Swift port has not been run on an iPhone yet. On Apple devices the
voice runs from Gradium's Core ML bundle of Phonon rather than the `tts/` folder here.

## Limitations

- **Reasoning is a 1B model's.** It converses, keeps context and handles simple logic, but makes
  arithmetic and multi-step mistakes often enough to notice.
- **A fragment transcribed with a question mark** ("Can you tell me?") is answered immediately.
- English only.
- The bundled WAV helpers read 16-bit PCM only; `generate()` itself takes audio samples.

## Files

```
config.json          pipeline and turn-detection settings
asr/                 Moonshine Tiny streaming, 8-bit quantized
llm/                 LFM2.5 1.2B Instruct, Q4_K_M, and its license
tts/                 Phonon 31m, q8, and the 42 voices in tts/voices/
samples/             the demo conversation and one clip per voice
```

## Licenses

Each bundled network keeps its own license; see `NOTICE`. Moonshine: MIT. Phonon 31m and its
voices: Apache 2.0. LFM2.5: LFM Open License v1.0 (`llm/LICENSE`), which allows commercial use only
to those with annual revenue under 10 million US dollars; above that a commercial license from
Liquid AI is needed.

The code, in the [GitHub repository](https://github.com/GiddyNaya/chopstick), is under the MIT
License.
