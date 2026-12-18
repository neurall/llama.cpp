#!/bin/bash
# build.sh OUTDIR "TYPES" "NS": one binary per type and n, 32 compiles at once on cpus 32-63
S=$(dirname $(readlink -f $0)); R=$S/../..; O=$1; mkdir -p $O
L=/p/bw/build-tmp/ptq1/build-dev/bin
for t in $2; do for n in $3; do echo "$t $n"; done; done | taskset -c 32-63 xargs -P ${JOBS:-32} -L 1 bash -c \
 'nvcc -O3 -std=c++17 -arch=sm_86 -DGGML_CUDA_USE_GRAPHS -DGGML_SHARED -DGGML_BACKEND_SHARED -DNDEBUG -D_GNU_SOURCE -DTY=GGML_TYPE_$0 -DNC=$1 -I'$R'/ggml/include -I'$R'/ggml/src -I'$R'/ggml/src/ggml-cuda '$S'/iqmv-proto.cu -o '$O'/iqmv-$0-$1 -L'$L' -lggml-cuda -lggml-base -lggml > '$O'/iqmv-$0-$1.log 2>&1 || echo FAIL $0 $1'
