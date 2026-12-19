# Chopstick v1 browser demo for Hugging Face Spaces (Docker SDK, free CPU hardware).
#
# The image holds the code (from GitHub) and the weights (from the Hugging Face
# model repository), so the Space starts without downloading anything. Set
# CHOPSTICK_REF to a commit to pin the code; rebuild the Space to update it.
FROM python:3.12-slim

# llama-cpp-python has no Linux wheel on PyPI: use its CPU wheel index when one
# matches, and keep a compiler around so it can build from source otherwise.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential cmake libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

ARG CHOPSTICK_REF=main
RUN pip install --no-cache-dir --user --prefer-binary \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
        "chopstick[web] @ git+https://github.com/GiddyNaya/chopstick@${CHOPSTICK_REF}"

# The weights: config.json and the three networks, about 930 MB.
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('giddynaya/Chopstick-v1', allow_patterns=['config.json', 'asr/*', 'llm/*', 'tts/*'])"

# A shared, public demo on two CPU cores: a few conversations at a time, each
# with a time limit, and nothing to download at start-up.
ENV CHOPSTICK_HOST=0.0.0.0 \
    CHOPSTICK_PORT=7860 \
    CHOPSTICK_MAX_SESSIONS=3 \
    CHOPSTICK_SESSION_SECONDS=300 \
    CHOPSTICK_THREADS=2 \
    CHOPSTICK_NOTICE="This is a shared demo on a free two-core server, so replies are slower than on your own device." \
    HF_HUB_OFFLINE=1

EXPOSE 7860
CMD ["chopstick-web"]
