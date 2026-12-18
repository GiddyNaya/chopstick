---
title: Chopstick v1
emoji: 🥢
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Talk to an ultralight speech-to-speech model
models:
  - giddynaya/Chopstick-v1
---

# Chopstick v1 demo

Talk to [Chopstick v1](https://huggingface.co/giddynaya/Chopstick-v1), an ultralight speech-to-speech
model, from your browser. Click the microphone, allow access, and speak; it answers when you
pause, and you can talk over it to interrupt. There is also a box for typing a question.

This Space runs the model on a free two-core server shared by everyone using it, so:

- replies are slower here than on your own machine or phone, where the model is meant to run;
- three conversations can run at once, and each one ends after five minutes;
- nothing you say is stored: audio is processed in memory and discarded.

Code and instructions for running it yourself:
[github.com/GiddyNaya/chopstick](https://github.com/GiddyNaya/chopstick).
