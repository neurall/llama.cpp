# HIP module of the Linux release and the Windows ggml-hip.dll configure (run.py): the release builder plus AMD's TheRock ROCm 10.1 tarball at /opt/rocm-10.1
# (gfx110X-all; its clang compiles every target the release names). Nothing of ROCm ships: users bring ROCm 7+.
FROM llama-rel-el8
ARG ROCM_TARBALL=therock-dist-linux-gfx110X-all-10.1.0.tar.gz
ARG ROCM_SHA256=0f5da124601786ab1b9fdbccfca83b931aae3bf7da9c604079ddb2dcfa65d717
RUN mkdir -p /opt/rocm-10.1 && cd /tmp && wget -q https://stable.repo.amd.com/rocm/core/tarball/${ROCM_TARBALL} \
 && echo "${ROCM_SHA256}  ${ROCM_TARBALL}" | sha256sum -c - && tar xf ${ROCM_TARBALL} -C /opt/rocm-10.1 && rm ${ROCM_TARBALL} && /opt/rocm-10.1/lib/llvm/bin/clang --version | head -1
