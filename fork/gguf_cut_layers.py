# keep the first N blocks of a (split) GGUF: block_count = N, per-layer arrays trimmed, blk.i tensors for i < N plus every non-block tensor. One output file.
import sys, re, glob
sys.path.insert(0, '/p/bw/build-tmp/rel_hot_order/gguf-py')
import gguf
src, n_keep, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
m = re.fullmatch(r'(.*)-\d{5}-of-(\d{5})\.gguf', src)
shards = [f'{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf' for i in range(1, int(m.group(2)) + 1)] if m else [src]
readers = [gguf.GGUFReader(s) for s in shards]
r0 = readers[0]
arch = r0.fields['general.architecture'].contents()
n_old = r0.fields[f'{arch}.block_count'].contents()
w = gguf.GGUFWriter(out, arch)
for f in r0.fields.values():
    if f.name == 'general.architecture' or f.name.startswith('GGUF.') or f.name.startswith('split.'): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    v = f.contents()
    if f.name == f'{arch}.block_count': v = n_keep
    elif vt == gguf.GGUFValueType.ARRAY and isinstance(v, list) and len(v) == n_old: v = v[:n_keep]
    w.add_key_value(f.name, v, vt, sub_type=st)
keep = []
for r in readers:
    for t in r.tensors:
        b = re.match(r'blk\.(\d+)\.', t.name)
        if b and int(b.group(1)) >= n_keep: continue
        keep.append((r, t))
for r, t in keep: w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for r, t in keep: w.write_tensor_data(t.data, tensor_endianess=r.endianess)
w.close()
print(f'{out}: {len(keep)} tensors, {n_keep} of {n_old} blocks')
