#!/usr/bin/env python3
"""Side file for Magnitude's MXFP8 GGUFs (magnitudedev/Ergo-GGUF).

Those files keep each non-routed matrix as F8_E4M3 codes in X.weight plus one UE8M0 exponent per 32 values in X.scale (I8, value 2^(b-127)).
llama.cpp has no separate scale tensors, so this writes every such X.weight decoded and quantized to Q8_0 (same 32-value blocks) into one side
GGUF. The fork's loader reads <model dir>/mxfp8-q8.gguf beside a Magnitude model on its own (or --moe tensor-file=PATH) and drops the X.scale tensors.

  mxfp8_side.py FIRST_SHARD.gguf [OUT.gguf]      (OUT default: mxfp8-q8.gguf beside the model)
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gguf-py'))
import gguf  # noqa: E402


def shards(first):
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', first)
    return sorted(glob.glob(f'{m.group(1)}-*-of-{m.group(2)}.gguf')) if m else [first]


def e4m3_lut():
    b = np.arange(256, dtype=np.uint32)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = (b & 7).astype(np.float64)
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((e == 15) & (m == 7), 0.0, v)   # NaN code: never in a weight, 0 rather than poison a block
    return (s * v).astype(np.float32)


LUT = e4m3_lut()


def to_q8_0(codes, scales):
    """codes: uint8 [rows, ne0] E4M3; scales: uint8 [rows, ne0/32] UE8M0 -> uint8 [rows, ne0/32*34] Q8_0 as ggml's quantize_row_q8_0_ref."""
    rows, ne0 = codes.shape
    v = LUT[codes].reshape(rows, ne0 // 32, 32) * np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)[..., None]
    amax = np.abs(v).max(axis=-1)
    d = amax / 127
    idv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    x = v * idv[..., None]
    q = (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int8)   # roundf: half away from zero
    out = np.empty((rows, ne0 // 32, 34), dtype=np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, ne0 // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.reshape(rows, ne0 // 32 * 34)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    first = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(first)), 'mxfp8-q8.gguf')
    readers = [gguf.GGUFReader(p) for p in shards(first)]
    ts = {t.name: t for r in readers for t in r.tensors}
    todo = [n for n, t in ts.items() if n.endswith('.weight') and t.tensor_type == gguf.GGMLQuantizationType.F8_E4M3 and n[:-7] + '.scale' in ts]
    if not todo:
        sys.exit('no F8_E4M3 tensor with a .scale tensor: not a Magnitude MXFP8 file')
    arch = readers[0].fields['general.architecture'].contents()
    # the residual gate as upstream's converter folds it (conversion/ergo.py): Magnitude keeps the raw gate w in post_<branch>_res_scale.
    #   out = sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)) * residual; sigmoid(w) goes into the post norm weight.
    # Written under the names the loader gives them (attn_resid_scale, ffn_resid_scale) and the post norms' own names.
    fold = {}
    for n, t in ts.items():
        m = re.match(r'blk\.(\d+)\.post_(attention|ffw)_res_scale\.weight$', n)
        if not m:
            continue
        b, br = m.group(1), m.group(2)
        g = np.asarray(t.data, dtype=np.float64)
        sg = 1.0 / (1.0 + np.exp(-g))
        norm = f'blk.{b}.post_{"attention" if br == "attention" else "ffw"}_norm.weight'
        fold[norm] = (np.asarray(ts[norm].data, dtype=np.float64) * sg).astype(np.float32)
        fold[f'blk.{b}.{"attn" if br == "attention" else "ffn"}_resid_scale.weight'] = (np.sqrt(1.0 + sg) * np.exp(-0.5 * np.logaddexp(0.0, g))).astype(np.float32)
    w = gguf.GGUFWriter(out + '.part', arch=arch)
    shapes = {}
    for n, a in fold.items():
        w.add_tensor_info(n, a.shape, a.dtype, a.nbytes, gguf.GGMLQuantizationType.F32)
    for n in todo:
        rows, ne0 = ts[n].data.shape
        assert ne0 % 32 == 0 and ts[n[:-7] + '.scale'].data.shape == (rows, ne0 // 32), n
        shapes[n] = (rows, ne0 // 32 * 34)
        w.add_tensor_info(n, shapes[n], np.dtype(np.uint8), rows * ne0 // 32 * 34, gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for n, a in fold.items():
        w.write_tensor_data(a)
    for i, n in enumerate(todo):
        c, s = ts[n].data, ts[n[:-7] + '.scale'].data.view(np.uint8)
        q = np.empty(shapes[n], dtype=np.uint8)
        step = max(1, (1 << 24) // c.shape[1])
        for r in range(0, c.shape[0], step):
            q[r:r + step] = to_q8_0(np.asarray(c[r:r + step]), np.asarray(s[r:r + step]))
        w.write_tensor_data(q)
        print(f'{i + 1}/{len(todo)} {n} {list(c.shape)}', flush=True)
    w.close()
    os.replace(out + '.part', out)
    print(f'wrote {out}: {len(todo)} tensors (+{len(fold)} folded gate tensors), {os.path.getsize(out) / 2**30:.2f} GiB')


def selftest():
    # 1.5 * 2^(130-127) = 12 in a block whose max is 12: q = 127 at d = 12/127; code 0x3C = 1.5, 0x00 = 0
    codes = np.zeros((1, 32), np.uint8); codes[0, 0] = 0x3C; codes[0, 1] = 0xBC
    q = to_q8_0(codes, np.full((1, 1), 130, np.uint8))
    d = q[0, :2].view(np.float16)[0]
    assert abs(float(d) - 12 / 127) < 1e-4 and q[0, 2].view(np.int8) == 127 and q[0, 3].view(np.int8) == -127 and not q[0, 4:].any(), q
    assert LUT[0x7E] == 448.0 and LUT[0x01] == 2.0 ** -9


if __name__ == '__main__':
    selftest()
    main()
