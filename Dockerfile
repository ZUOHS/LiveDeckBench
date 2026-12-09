FROM ubuntu:22.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git util-linux \
    libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev \
    libffi-dev liblzma-dev libncursesw5-dev xz-utils \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://www.python.org/ftp/python/3.10.20/Python-3.10.20.tgz \
      | tar xz -C /tmp \
    && cd /tmp/Python-3.10.20 \
    && ./configure --prefix=/opt/python --with-ensurepip=install \
    && make -j2 && make install \
    && rm -rf /tmp/Python-3.10.20
ENV PATH="/opt/python/bin:${PATH}"
WORKDIR /opt/livedeckbench
COPY requirements.lock ./
COPY configs/runtime-ubuntu22.04.json configs/runtime-ubuntu22.04.json
COPY configs/font-sources.json configs/font-sources.json
COPY configs/runtime/evaluation.yaml configs/runtime/evaluation.yaml
COPY tools/agent_loop/setup_runtime.sh tools/agent_loop/setup_runtime.sh
COPY tools/agent_loop/install_fonts.py tools/agent_loop/install_fonts.py
RUN INSTALL_PROJECT=0 PYTHON_BIN=/opt/python/bin/python3.10 bash tools/agent_loop/setup_runtime.sh
FROM runtime AS benchmark
COPY . .
RUN .venv/bin/python -m pip install --no-deps --editable .
ENTRYPOINT ["bash", "tools/run.sh"]
CMD ["all"]
