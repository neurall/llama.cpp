# Linux release builder: CUDA 13.4 on Rocky Linux 8 (glibc 2.28: the binaries run on RHEL 8+, Ubuntu 20.04+, Debian 10+ and everything newer)
# CUDA_IMAGE: run.py's REL_IMAGES picks it (CUDA 12.9 for the Volta / V100 module, which CUDA 13 no longer builds)
ARG CUDA_IMAGE=nvidia/cuda:13.4.1-devel-rockylinux8
FROM ${CUDA_IMAGE}
RUN dnf install -y --disablerepo=cuda epel-release && dnf install -y --disablerepo=cuda gcc-toolset-13 git make cmake python3 perl-core wget tar xz which diffutils && dnf clean all
# OpenSSL 3 built from source, static, so HTTPS works on every distro with no libssl dependency (EL8 only ships 1.1.1)
ARG OPENSSL=3.0.15
RUN source /opt/rh/gcc-toolset-13/enable && cd /tmp && wget -q https://www.openssl.org/source/openssl-${OPENSSL}.tar.gz && tar xf openssl-${OPENSSL}.tar.gz \
 && cd openssl-${OPENSSL} && ./Configure no-shared no-tests -fPIC --prefix=/opt/openssl --libdir=lib linux-x86_64 && make -j$(nproc) && make install_sw && cd / && rm -rf /tmp/openssl-*
ENV OPENSSL_ROOT_DIR=/opt/openssl
# clang for the C/C++ of every CPU variant (measured 2026-10-03: faster than gcc-toolset-13, which has a code generation regression; same compiler as the Windows release). nvcc keeps gcc-toolset-13 as host compiler.
# clang 21 picks gcc-toolset-15 for headers and static libstdc++/libgcc (newest wins), the build pins it explicitly with --gcc-install-dir
RUN dnf install -y clang llvm libomp libomp-devel gcc-toolset-15-gcc-c++ && dnf clean all
# The W10 builder has nvcc 13.4.92 with CCCL 3.4.3. CUB kernel names carry the CCCL version, so both machines must use the same one or the kernel files of one cannot serve the other's host library.
RUN if rpm -q cuda-nvcc-13-4; then dnf install -y cuda-nvcc-13-4-13.4.92 cuda-crt-13-4-13.4.92 libnvvm-13-4-13.4.92 libnvptxcompiler-13-4-13.4.92 cuda-nvrtc-13-4-13.4.92 cuda-nvrtc-devel-13-4-13.4.92 cuda-cuobjdump-13-4-13.4.92 cccl-13-4-13.3.4.3.1 && dnf clean all; fi
# lld (lld-link) and ninja for run.py xwin, the Windows cross build in this image (Makefiles left most cores idle)
RUN dnf install -y --enablerepo=powertools lld ninja-build && dnf clean all
# ccache 4.9.1 (EL8's 3.7.7 passes every .cu and HIP file through uncached) behind ccache-wrap.sh, which runs nvcc with its threads and slots
ARG CCACHE=4.9.1
ARG CCACHE_SHA256=d33f17ca6e02918cdc44738ce3adacb586bca65374ff1ceb0c4b2f1c87a24bef
RUN cd /tmp && wget -q https://github.com/ccache/ccache/releases/download/v${CCACHE}/ccache-${CCACHE}-linux-x86_64.tar.xz \
 && echo "${CCACHE_SHA256}  ccache-${CCACHE}-linux-x86_64.tar.xz" | sha256sum -c - && tar xf ccache-${CCACHE}-linux-x86_64.tar.xz \
 && mkdir -p /opt/ccache && install -m 755 ccache-${CCACHE}-linux-x86_64/ccache /opt/ccache/ccache && rm -rf /tmp/ccache-*
COPY ccache-wrap.sh /usr/local/bin/ccache
