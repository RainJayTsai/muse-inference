FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y \
    --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    muse-inference==0.1.0rc7

WORKDIR /app

EXPOSE 8000

ENTRYPOINT ["muse-inference"]
CMD ["serve"]

COPY patches/ /app/patches/
RUN python /app/patches/patch_queue.py && \
    python /app/patches/patch_reasoning.py

RUN python /app/patches/patch_responses.py

RUN python /app/patches/patch_aliases.py
