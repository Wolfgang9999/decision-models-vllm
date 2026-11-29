# Base Labs decision models on vLLM (joey-1, elephant-1, groundhog-1, bison-1): the pinned vLLM nightly image plus a
# Python-only overlay of open PRs (see README). Nothing is compiled; the overlay layer is about 1 MB. The entrypoint
# stays the base image's `vllm serve`, so this is a drop-in replacement for vllm/vllm-openai (Helm charts,
# `docker run IMAGE MODEL`).
#
# Two targets:
#   base             -> :latest (alias :groundhog)   every model, BF16 weights or any checkpoint vLLM loads
#   groundhog-w8a8   -> :groundhog-w8a8              base + the A100 fused-MoE config tuned for groundhog-1-W8A8's INT8
#                                                    experts, selected through VLLM_TUNED_CONFIG_FOLDER. Use it for that
#                                                    checkpoint only: INT8 and BF16 experts look up the same file name.
ARG VLLM_COMMIT=70b67cf80585b671b57ea748232ff6c68e7ba4d7
ARG BASE_IMAGE=vllm/vllm-openai:nightly-${VLLM_COMMIT}
FROM ${BASE_IMAGE} AS base
COPY overlay /opt/decision/overlay
COPY install_overlay.py /opt/decision/install_overlay.py
RUN python3 /opt/decision/install_overlay.py
LABEL org.opencontainers.image.source="https://github.com/Wolfgang9999/decision-models-vllm" \
      org.opencontainers.image.description="vLLM nightly + open PRs to serve Base Labs decision models (joey-1, elephant-1, groundhog-1) on vLLM" \
      org.opencontainers.image.licenses="Apache-2.0"

FROM base AS groundhog-w8a8
COPY tuned/moe/groundhog-1-w8a8 /opt/decision/tuned/moe/groundhog-1-w8a8
ENV VLLM_TUNED_CONFIG_FOLDER=/opt/decision/tuned/moe/groundhog-1-w8a8
LABEL org.opencontainers.image.description="vLLM nightly + open PRs + A100 INT8 fused-MoE tuning to serve groundhog-1-W8A8"
