# Build from the project root:  docker build -f deploy/Dockerfile -t sagrada:0.2.0rc3.post1 .
#
# The release in the base image tag must match the driver on the host.
ARG BASE_IMAGE=intel/gaudi-pytorch-installer:1.24.3-270-ptfork-2.14.1-ubuntu24.04
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="sagrada" \
      org.opencontainers.image.description="LLM inference engine for Intel Gaudi 3" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    PT_HPU_LAZY_MODE=0

WORKDIR /opt/sagrada
COPY deploy/requirements.txt deploy/requirements.txt
# xgrammar asks for torch and for a CUDA compiler package. Installing it without dependencies keeps pip from replacing
# Intel's torch; what it really needs is listed here.
RUN python3 -c "import torch; print(torch.__version__)" > /tmp/torch.before \
 && python3 -m pip install --no-cache-dir -r deploy/requirements.txt \
 && python3 -m pip install --no-cache-dir "apache-tvm-ffi==0.1.16" \
 && python3 -m pip install --no-cache-dir --no-deps "xgrammar==0.2.9" \
 && python3 -c "import torch; print(torch.__version__)" > /tmp/torch.after \
 && { cmp /tmp/torch.before /tmp/torch.after \
      || { echo "ERROR: a dependency replaced the Gaudi build of torch"; exit 1; }; } \
 && rm /tmp/torch.before /tmp/torch.after

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY sagrada sagrada
COPY deploy/entrypoint.sh /usr/local/bin/sagrada-entrypoint
RUN python3 -m pip install --no-cache-dir --no-deps . \
 && chmod 0755 /usr/local/bin/sagrada-entrypoint \
 && mkdir -p /var/cache/sagrada /reports \
 && python3 -c "import xgrammar, transformers, fastapi, aiohttp" \
 && sagrada --version

EXPOSE 8000
# Loading and warm-up can take a long time; until then the container counts as starting, not as unhealthy.
HEALTHCHECK --interval=15s --timeout=10s --retries=4 --start-period=3h \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"]
ENTRYPOINT ["sagrada-entrypoint"]
CMD ["--help"]
