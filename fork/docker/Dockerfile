# Linux release builder: CUDA 13.4 on Rocky Linux 8 (glibc 2.28: the binaries run on RHEL 8+, Ubuntu 20.04+, Debian 10+ and everything newer)
# CUDA_IMAGE: run.py's REL_IMAGES picks it (CUDA 12.9 for the Volta / V100 module, which CUDA 13 no longer builds)
ARG CUDA_IMAGE=nvidia/cuda:13.4.1-devel-rockylinux8
FROM ${CUDA_IMAGE}
RUN dnf install -y --disablerepo=cuda epel-release && dnf install -y --disablerepo=cuda gcc-toolset-13 git make cmake python3 perl-core wget tar xz which diffutils ccache && dnf clean all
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
