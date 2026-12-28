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

# The wheel supplies the CUDA worker and the vendored server. This branch supplies
# the Python code on top, so raise this version when upstream releases a new one.
RUN pip install --no-cache-dir \
    muse-inference==0.1.0rc7

COPY python/src/muse_inference/ default_config.toml models.yaml \
    /usr/local/lib/python3.12/site-packages/muse_inference/

WORKDIR /app

EXPOSE 8000

ENTRYPOINT ["muse-inference"]
CMD ["serve"]
