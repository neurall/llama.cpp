# Windows release builds on the Linux machine: W10's own toolchain (N:\vs, N:\nv, N:\llvm22, copied once into
# /p/bw/data/wintc) runs under Wine, mounted at the same drive letter N:, so winbuild-rel.bat needs no change.
FROM ubuntu:24.04
RUN dpkg --add-architecture i386 && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      wine wine64 wine32:i386 ca-certificates git && rm -rf /var/lib/apt/lists/*
ENV WINEDEBUG=-all WINEPREFIX=/wine
RUN wineboot -i 2>/dev/null; wineserver -w; true
