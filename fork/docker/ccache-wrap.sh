#!/bin/sh
# /usr/local/bin/ccache of the build images (fork/docker/Dockerfile): ccache 4.9.1 at /opt/ccache (EL8's 3.7.7 does not cache nvcc) behind this wrapper.
# nvcc gets --threads=N: its file's GPU targets (--generate-code / -gencode) compile side by side, one thread a target (at most the CPU count).
# The count is fixed when nvcc starts and never grows, so dividing by the nvcc processes running then left the slow last files on 1 thread each
# (release 2026-12-13: 3 fattn-mma files, 8 targets one after another, 35+ min at 3% CPU); the slots below keep the CPU full and the memory bounded,
# and the last files keep their 8 threads (user 2026-12-11 "1 for 64 compiles and 64 for 1").
# nvcc also gets --split-compile=SPLIT: each target's optimizer runs on SPLIT threads, so a slow single target (fattn-mma at sm_103/sm_120a, 10+ min)
# no longer holds one core alone at the end (release 2026-12-13: 7 files left, 37% CPU; user "fix it raise threads"); nvcc --help: minimal if any
# effect on the binary. Slots shrink so threads x SPLIT x slots stays about 2x the CPUs.
# ccache leaves --threads=* and --split-compile=* out of its hash: the objects do not change and the cache keys stay the same.
CC_BIN=/opt/ccache/ccache
export CCACHE_IGNOREOPTIONS="${CCACHE_IGNOREOPTIONS:+$CCACHE_IGNOREOPTIONS }--threads=* --split-compile=*"
# Tunable while a build runs: each nvcc start reads $CCACHE_DIR/nvcc.conf (the shared ccache directory; lines NVCC_THREADS=, NVCC_SPLIT=,
# NVCC_SLOTS=), then the same names from the environment, then the defaults below. An nvcc already running keeps what it started with.
[ -n "$CCACHE_DIR" ] && [ -r "$CCACHE_DIR/nvcc.conf" ] && . "$CCACHE_DIR/nvcc.conf"
SPLIT=${NVCC_SPLIT:-4}
nv=0
for a in "$@"; do case "$a" in */nvcc|nvcc) nv=1; break ;; esac; done
if [ $nv = 1 ]; then
    t=0; for a in "$@"; do case "$a" in --generate-code*|-gencode*|--gpu-architecture*|-arch*) t=$((t + 1)) ;; esac; done
    [ $t -lt 1 ] && t=1
    cpus=$(nproc 2>/dev/null || echo 8)
    k=${NVCC_THREADS:-$t}; [ $k -gt $cpus ] && k=$cpus; [ $k -lt 1 ] && k=1
    # at most CPUs / threads nvcc at once (one of S slot locks, held until nvcc ends): make runs -j CPUs so C++ files fill the cores, the nvcc
    # beyond the slots wait without CPU (user 2026-12-13 "just keep cpu saturated"; 64 nvcc x 8 threads ran out of memory at 12:01)
    S=${NVCC_SLOTS:-$((cpus * 2 / (k * SPLIT)))}; [ $S -lt 1 ] && S=1
    D=/tmp/nvcc-slots; mkdir -p "$D" 2>/dev/null
    while :; do
        i=0; got=0
        while [ $i -lt $S ]; do
            exec 9>"$D/$i"
            if flock -n 9; then got=1; break; fi
            i=$((i + 1))
        done
        [ $got = 1 ] && break
        sleep 1
    done
    out=""; done_=0
    for a in "$@"; do
        out="$out $(printf '%s' "$a" | sed "s/'/'\\\\''/g; s/^/'/; s/\$/'/")"
        if [ $done_ = 0 ]; then case "$a" in */nvcc|nvcc) out="$out '--threads=$k' '--split-compile=$SPLIT'"; done_=1 ;; esac; fi
    done
    eval "set -- $out"
    # nvcc --split-compile can fail on a file with "error: Failed to read bitcode" (CUDA 13.4, concat.cu after the PTQ1_0 merge 2026-12-16; the same
    # command without it compiles): that file is compiled again once without --split-compile
    # one line per nvcc call in $CCACHE_DIR/nvcc-times.log (host: the ccache directory): end time, seconds, rc, threads, split, targets, build dir, source
    # (user 2026-12-16 "add log of build time per file": the release build's tail is a few slow files; run.py buildtimes sums it)
    src=""; for a in "$@"; do case "$a" in *.cu) src=$a ;; esac; done
    tlog() { [ -n "$CCACHE_DIR" ] && printf '%s %s %s %s %s %s %s %s\n' "$(date +%F_%T)" "$(( $(date +%s) - t0 ))" "$1" "$k" "$2" "$t" "$PWD" "$src" >> "$CCACHE_DIR/nvcc-times.log" 2>/dev/null; }
    t0=$(date +%s)
    $CC_BIN "$@"
    rc=$?; tlog $rc $SPLIT
    [ $rc = 0 ] && exit 0
    [ "$SPLIT" -gt 1 ] || exit $rc
    echo "wrap.sh: nvcc failed with --split-compile=$SPLIT (rc $rc), compiling once more without it" >&2
    out=""
    for a in "$@"; do case "$a" in --split-compile=*) ;; *) out="$out $(printf '%s' "$a" | sed "s/'/'\\\\''/g; s/^/'/; s/\$/'/")" ;; esac; done
    eval "set -- $out"
    t0=$(date +%s)
    $CC_BIN "$@"
    rc=$?; tlog $rc 1
    exit $rc
fi
exec $CC_BIN "$@"
