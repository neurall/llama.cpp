#!/usr/bin/env python3
r"""Read a remote GGUF over HTTP range requests: list it, or take tensors out of it, without downloading the file.

usage: gguf_remote.py <url> [name-filter]                                      prints the keys and the matching tensors with their byte ranges
       gguf_remote.py [--pick=REGEX | --tensors=LIST] [--only] [--list] <local.gguf> <out.gguf> <remote>     fetches tensors
As a module: header(url) -> (kv dict, tensors list, data_start)

Cherry-pick tensors of a remote GGUF into a local GGUF of the same model, fetching only those tensors.

Only the remote file headers and the picked tensors are downloaded, with HTTP range requests. A picked tensor
replaces the local tensor of the same name or is added. Default pick: every remote tensor the local file lacks
(MTP / NextN layers, attention indexers, anything a conversion dropped); layers past the local block_count grow
block_count, nextn_predict_layers and the per-layer arrays, and remote metadata keys the local file lacks are added.

  remote: an HF repo and file prefix, "owner/repo/[subdir/]prefix" (all shards whose name starts with the
          prefix, read from the HF API), or one https URL of a .gguf file.
  --pick=REGEX: the tensor names to take (re.search), e.g. --pick='^blk\.\d+\.ffn_down_exps' for a better quant
  --tensors=LIST: these exact names, comma separated, or @FILE with one name per line; a name the remote lacks is an error
  --only: write only the picked tensors + the local metadata (a head file for -md / mtp_head); default when the
          local model is split in shards (the trunk is not rewritten). --mtp-only is the old name.
  --list: print what would be fetched and stop.
The MTP layers only draft; the trunk verifies them, so a different quant or checkpoint lowers acceptance only.
"""
import json, os, re, shutil, struct, sys, urllib.request
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'gguf-py'))  # repo's gguf-py
import gguf

T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}  # 8 str, 9 arr
GGML = {int(k): (ts, bs) for k, (bs, ts) in gguf.GGML_QUANT_SIZES.items()}  # bytes per block, block size


class Remote:
    def __init__(self, url):
        self.url, self.buf, self.pos = url, b'', 0

    def need(self, n):
        while len(self.buf) < self.pos + n:  # fetch in growing chunks
            want = max(1 << 22, len(self.buf))
            req = urllib.request.Request(self.url, headers={'Range': f'bytes={len(self.buf)}-{len(self.buf) + want - 1}'})
            self.buf += urllib.request.urlopen(req).read()

    def read(self, n):
        self.need(n)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u(self, fmt):
        return struct.unpack('<' + fmt, self.read(struct.calcsize(fmt)))[0]

    def s(self):
        return self.read(self.u('Q')).decode('utf-8', 'replace')

    def val(self, t):
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u('I'), self.u('Q')
            return [self.val(et) for _ in range(n)]
        return self.u(T[t])


def header(url):
    r = Remote(url)
    assert r.read(4) == b'GGUF'
    r.u('I')
    nt, nkv = r.u('Q'), r.u('Q')
    kv = {}
    for _ in range(nkv):
        k = r.s()
        kv[k] = r.val(r.u('I'))
    tensors = []
    for _ in range(nt):
        name = r.s()
        dims = [r.u('Q') for _ in range(r.u('I'))]
        typ, off = r.u('I'), r.u('Q')
        n = 1
        for d in dims:
            n *= d
        bs, blk = GGML[typ]
        tensors.append({'name': name, 'dims': dims, 'type': typ, 'offset': off, 'size': n // blk * bs})
    align = kv.get('general.alignment', 32)
    data_start = (r.pos + align - 1) // align * align
    return kv, tensors, data_start


def remote_urls(spec):
    if spec.startswith('https://'):
        return [spec]
    parts = spec.split('/')
    repo, prefix = '/'.join(parts[:2]), '/'.join(parts[2:])
    sub = os.path.dirname(prefix)
    api = f'https://huggingface.co/api/models/{repo}/tree/main' + (f'/{sub}' if sub else '')
    files = sorted(f['path'] for f in json.load(urllib.request.urlopen(api))
                   if f['type'] == 'file' and f['path'].startswith(prefix) and f['path'].endswith('.gguf'))
    if not files:
        sys.exit(f'no .gguf files starting with {prefix!r} in {repo}')
    return [f'https://huggingface.co/{repo}/resolve/main/{f}' for f in files]


def remote_type(v):
    """GGUF value type of a value read by gguf_remote (which keeps no types): ints as UINT32 (INT32 if negative)"""
    T = gguf.GGUFValueType
    if isinstance(v, bool): return T.BOOL, None
    if isinstance(v, int): return (T.INT32 if v < 0 else T.UINT32), None
    if isinstance(v, float): return T.FLOAT32, None
    if isinstance(v, str): return T.STRING, None
    if isinstance(v, list) and v:
        et, _ = remote_type(v[0])
        if et is not None and all(remote_type(x)[0] in (et, T.UINT32, T.INT32) for x in v):
            if et in (T.UINT32, T.INT32): et = T.INT32 if any(x < 0 for x in v) else T.UINT32
            return T.ARRAY, et
    return None, None


def fetch():
    flags = {a.split('=')[0] for a in sys.argv[1:] if a.startswith('--')}
    pick = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--pick=')), None)
    names = next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--tensors=')), None)
    if names is not None:
        names = set((open(names[1:]).read() if names.startswith('@') else names.replace(',', '\n')).split())
    want = lambda n: n in names if names is not None else re.search(pick, n) if pick else n not in local_names
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) != 3:
        sys.exit(__doc__)
    src, dst, spec = args

    reader = gguf.GGUFReader(src)
    arch = reader.fields['general.architecture'].contents()
    n_layer = int(reader.fields[f'{arch}.block_count'].contents())
    split = 'split.count' in reader.fields and int(reader.fields['split.count'].contents()) > 1
    only = bool(flags & {'--only', '--mtp-only'})
    if split and not only:
        only = True
        print('local model is split: writing the picked tensors only (--only)')

    local_names = {t.name for t in reader.tensors}
    if split:   # the other shards' tensors count as present (names only)
        import glob
        n = int(reader.fields['split.count'].contents())
        base = re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', src)
        shards = sorted(glob.glob(f'{base}-?????-of-{n:05d}.gguf'))
        assert len(shards) == n, f'found {len(shards)} of {n} shards of {base}'
        for f in shards:
            if os.path.realpath(f) != os.path.realpath(src):
                local_names |= {t.name for t in gguf.GGUFReader(f).tensors}
    urls = remote_urls(spec)
    kv_remote, new, root = None, [], []
    for url in urls:
        kv, tensors, ds = header(url)
        kv_remote = kv_remote or kv
        new += [dict(t, url=url, start=ds + t['offset']) for t in tensors
                if want(t['name'])]
        root += [dict(t, url=url, start=ds + t['offset']) for t in tensors if not t['name'].startswith('blk.') and t['size'] < 1 << 20]
    if names is not None and (lost := names - {t['name'] for t in new}):
        sys.exit(f'not in the remote file: {sorted(lost)}')
    rarch = kv_remote['general.architecture']
    r_nextn = kv_remote.get(f'{rarch}.nextn_predict_layers', 0)
    r_layers = kv_remote[f'{rarch}.block_count']
    if not new:
        sys.exit(f'no tensor picked ({names or pick or "missing locally"}) in the remote file ({rarch}, block_count {r_layers}, nextn {r_nextn})')
    blks = [int(t['name'].split('.')[1]) for t in new if t['name'].startswith('blk.')]
    n_mtp = max(0, 1 + max(blks, default=-1) - n_layer)   # layers past the local block_count
    assert n_mtp == 0 or r_layers == n_layer + n_mtp, f'remote block_count {r_layers} != local {n_layer} + {n_mtp} added layers'
    for t in new:   # a replaced tensor must keep its shape
        lt = next((x for x in reader.tensors if x.name == t['name']), None)
        assert lt is None or [int(d) for d in lt.shape] == t['dims'], f"{t['name']}: local {list(lt.shape)} != remote {t['dims']}"
    for key in ('embedding_length', 'vocab_size'):
        lk, rk = f'{arch}.{key}', f'{rarch}.{key}'
        if lk in reader.fields and rk in kv_remote:
            assert int(reader.fields[lk].contents()) == kv_remote[rk], f'{key}: local {reader.fields[lk].contents()} != remote {kv_remote[rk]}'
    if only and n_mtp:   # a head file reads the target's embeddings and output layer, but its final norm comes along (GLM, DeepSeek, MiMo)
        new += [t for t in root if t['name'] not in {x['name'] for x in new}]
    print(f'{rarch} -> {arch}: {sum(t["name"] in local_names for t in new)} replaced, {sum(t["name"] not in local_names for t in new)} added, {n_mtp} added layer(s), {len(new)} tensors, {sum(t["size"] for t in new) / 2**30:.2f} GiB from {len(urls)} file(s)')
    if '--list' in flags:
        for t in new:
            print(' ', t['name'], t['dims'], gguf.GGMLQuantizationType(t['type']).name, f"{t['size'] / 2**20:.1f} MiB")
        return

    cache = dst + '.mtp-parts'   # raw quantized bytes, kept so a broken run resumes
    os.makedirs(cache, exist_ok=True)
    for t in new:
        f = os.path.join(cache, t['name'])
        if os.path.exists(f) and os.path.getsize(f) == t['size']:
            continue
        req = urllib.request.Request(t['url'], headers={'Range': f"bytes={t['start']}-{t['start'] + t['size'] - 1}"})
        with urllib.request.urlopen(req) as r, open(f, 'wb') as o:
            while chunk := r.read(1 << 24):
                o.write(chunk)
        assert os.path.getsize(f) == t['size'], t['name']
        print('got', t['name'], f"{t['size'] / 2**20:.1f} MiB", flush=True)

    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    local_keys = set()
    for field in reader.fields.values():
        if field.name == 'general.alignment':   # the writer lays out at its default: a source's 4096 would move every tensor on load
            continue
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.') or field.name.startswith('split.'):
            continue
        local_keys.add(field.name)
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == f'{arch}.block_count':
            val = n_layer + n_mtp
        elif field.name == f'{arch}.nextn_predict_layers' and n_mtp:
            val = n_mtp
        elif n_mtp and vt == gguf.GGUFValueType.ARRAY and isinstance(val, list) and len(val) == n_layer:
            # per-layer array: append the MTP layers' values from the remote file
            rv = kv_remote.get(field.name.replace(f'{arch}.', f'{rarch}.', 1))
            assert rv is None or len(rv) in (n_layer, n_layer + n_mtp), f'{field.name}: {len(rv)} values in the remote file, {n_layer} layers here'
            if len(set(val)) == 1 and (rv is None or len(rv) == n_layer):   # one value for every layer (a clamp limit): the loader wants it for the added layers too (DeepSeek V4)
                val = val + val[:1] * n_mtp
            elif field.name.endswith('.attention.recurrent_layers') and (rv is None or len(rv) == n_layer):   # MTP layers have full attention (conversion/qwen.py)
                val = val + [False] * n_mtp
            elif rv is not None:   # a key for the trunk only (indexer.types) stays that way
                val = val + rv[n_layer:]
        writer.add_key_value(field.name, val, vt, sub_type=st)
    if n_mtp and f'{arch}.nextn_predict_layers' not in local_keys:
        writer.add_key_value(f'{arch}.nextn_predict_layers', n_mtp, gguf.GGUFValueType.UINT32)
    # hyperparameters only the remote file has, needed by added tensors (GLM's shared expert width, an indexer's head count)
    added = any(t['name'] not in local_names for t in new)
    for k, v in kv_remote.items():
        lk = k.replace(f'{rarch}.', f'{arch}.', 1)
        if not added or not k.startswith(f'{rarch}.') or lk in local_keys or lk == f'{arch}.nextn_predict_layers':
            continue
        vt, st = remote_type(v)
        if vt is None:
            print('skipping remote key of unknown type', lk); continue
        print('adding remote key', lk, v if not isinstance(v, list) else f'[{len(v)} values]')
        writer.add_key_value(lk, v, vt, sub_type=st)

    picked = {t['name'] for t in new}
    trunk = [] if only else [t for t in reader.tensors if t.name not in picked]
    for t in trunk:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    arrays = []
    for t in new:
        qt = gguf.GGMLQuantizationType(t['type'])
        bs, ts = gguf.GGML_QUANT_SIZES[qt]
        d = t['dims']
        a = np.memmap(os.path.join(cache, t['name']), dtype=np.uint8, mode='r')
        a = a.reshape(*reversed(d[1:]), d[0] // bs * ts) if len(d) > 1 else a.reshape(d[0] // bs * ts)
        writer.add_tensor_info(t['name'], a.shape, a.dtype, a.nbytes, qt)
        arrays.append(a)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in trunk:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    for a in arrays:
        writer.write_tensor_data(a)
    writer.close()
    print('wrote', dst)
    # a model without a tokenizer reads tokenizer.gguf beside it (ERNIE 5.5): the new file needs one beside it too
    side, to = (os.path.join(os.path.dirname(os.path.abspath(f)), 'tokenizer.gguf') for f in (src, dst))
    if 'tokenizer.ggml.model' not in reader.fields and os.path.exists(side) and not os.path.exists(to):
        shutil.copyfile(side, to)
        print('wrote', to)


def listing(args):
    kv, tensors, ds = header(args[0])
    flt = args[1] if len(args) > 1 else None
    for k, v in kv.items():
        if not isinstance(v, list):
            print('kv', k, v)
    for t in tensors:
        if not flt or flt in t['name']:
            print(t['name'], t['dims'], 'type', t['type'], f"bytes {ds + t['offset']}-{ds + t['offset'] + t['size'] - 1}", f"{t['size'] / 2**20:.1f} MiB")


if __name__ == '__main__':
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(pos) == 3:
        fetch()
    elif len(pos) in (1, 2):
        listing(pos)
    else:
        sys.exit(__doc__)
