FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TERM=xterm

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        binutils \
        build-essential \
        bzip2 \
        ca-certificates \
        cmake \
        curl \
        file \
        flintqs \
        gdb \
        git \
        gmp-ecm \
        gzip \
        jq \
        libeigen3-dev \
        libfplll-dev \
        libgmp-dev \
        libimage-exiftool-perl \
        libmpfr-dev \
        libopenblas-dev \
        ltrace \
        make \
        msolve \
        nano \
        ncurses-term \
        netcat-openbsd \
        nmap \
        p7zip-full \
        python3 \
        python3-dev \
        python3-gmpy2 \
        python3-pip \
        python3-sympy \
        python3-venv \
        strace \
        tar \
        unzip \
        wget \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir \
        argon2-cffi \
        cysignals \
        fpylll \
        numpy \
        pwntools \
        pycryptodome \
        python-flint \
        requests \
        z3-solver \
    && printf '#!/usr/bin/env bash\npython3 -m pwnlib.commandline.checksec "$@"\n' > /usr/local/bin/checksec \
    && chmod +x /usr/local/bin/checksec

RUN git clone --depth 1 https://github.com/keeganryan/flatter.git /tmp/flatter \
    && mkdir -p /tmp/flatter/build \
    && cd /tmp/flatter/build \
    && cmake .. \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && rm -rf /tmp/flatter

COPY rsa_factordb.py /usr/local/bin/rsa_factordb
RUN chmod +x /usr/local/bin/rsa_factordb

RUN useradd -m -s /bin/bash ctf

USER ctf
WORKDIR /work
