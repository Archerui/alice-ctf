FROM alice-sandbox:base

USER root
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        binutils \
        build-essential \
        elfutils \
        gdb \
        gdb-multiarch \
        ltrace \
        make \
        patchelf \
        python3-dev \
        strace \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir \
        capstone \
        ropgadget \
        z3-solver \
    && printf '#!/usr/bin/env bash\npython3 -m pwnlib.commandline.checksec "$@"\n' > /usr/local/bin/checksec \
    && chmod +x /usr/local/bin/checksec

USER ctf
WORKDIR /work
