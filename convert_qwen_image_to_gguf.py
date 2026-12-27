#!/usr/bin/env python3
"""Packs the image model and the picture decoder of Qwen-Image-2.1 into one file for --mmproj.

The image model comes from a GGUF without metadata (its tensors are copied as they are), the
picture encoder and decoder (VAE) from the safetensors file with 2D convolutions.
The text encoder, Qwen3-VL-8B, is a separate model for -m. Its vision encoder (--vision, the mmproj
file of that model) joins this file: editing a picture needs it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if (Path(__file__).parent / "gguf-py").exists():
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402

PREFIX_DIT = "v.gen.dit."
PREFIX_VAE = "v.gen.vae."

# statistics of the latent channels, the image model works on (latent - mean) / std
LATENT_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]
LATENT_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]


def read_safetensors(path: Path):
    """Yields the name and the F32 data of each BF16 tensor."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n_header = int.from_bytes(raw[:8].tobytes(), "little")
    header = json.loads(raw[8:8 + n_header].tobytes())
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {info['dtype']}")
        begin, end = (8 + n_header + o for o in info["data_offsets"])
        bits = raw[begin:end].view(np.uint16).astype(np.uint32) << 16
        yield name, bits.view(np.float32).reshape(info["shape"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dit", type=Path, help="image model, GGUF")
    parser.add_argument("vae", type=Path, help="picture encoder and decoder, safetensors")
    parser.add_argument("outfile", type=Path, help="file to write")
    parser.add_argument("--vision", type=Path, help="vision encoder of Qwen3-VL-8B, GGUF")
    args = parser.parse_args()
    if args.outfile.exists():
        sys.exit(f"{args.outfile} exists already")

    dit = {t.name.removeprefix("model.diffusion_model."): t for t in gguf.GGUFReader(args.dit).tensors}
    n_embd = int(dit["img_in.weight"].shape[1])
    n_head = n_embd // int(dit["transformer_blocks.0.attn.norm_q.weight"].shape[0])
    n_layer = 1 + max(int(name.split(".")[1]) for name in dit if name.startswith("transformer_blocks."))

    writer = gguf.GGUFWriter(args.outfile, "clip")
    writer.add_type("mmproj")
    writer.add_name("Qwen-Image-2.1")
    writer.add_bool("clip.has_gen_image_encoder", True)
    writer.add_string("clip.gen.image.projector_type", "qwen_image_2.1")
    writer.add_uint32("clip.gen.image.embedding_length", n_embd)
    writer.add_uint32("clip.gen.image.feed_forward_length", int(dit["transformer_blocks.0.img_mlp.out.weight"].shape[0]))
    writer.add_uint32("clip.gen.image.block_count", n_layer)
    writer.add_uint32("clip.gen.image.attention.head_count", n_head)
    writer.add_uint32("clip.gen.image.projection_dim", int(dit["txt_in.in_layer.weight"].shape[0]))
    writer.add_float32("clip.gen.image.attention.layer_norm_epsilon", 1e-6)

    if args.vision:
        vision = gguf.GGUFReader(args.vision)
        for key, field in vision.fields.items():
            if key == "clip.projector_type":
                key = "clip.vision.projector_type"  # each part of the file names its own
            if key.startswith("clip."):
                kind = field.types[0]
                writer.add_key_value(key, field.contents(), kind, field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None)
        for t in vision.tensors:
            writer.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)

    for name, t in dit.items():
        writer.add_tensor(PREFIX_DIT + name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)

    for name, data in read_safetensors(args.vae):
        if ".time_conv." in name:
            continue  # joins the frames of a video, a single picture never runs it
        if data.ndim == 4 and name.endswith(".weight"):
            half = data.astype(np.float16)
            if not np.isfinite(half).all():
                raise ValueError(f"{name}: a value does not fit F16")
            writer.add_tensor(PREFIX_VAE + name, half)
        else:
            writer.add_tensor(PREFIX_VAE + name, data.reshape(-1))
    writer.add_tensor(PREFIX_VAE + "latent_mean", np.array(LATENT_MEAN, dtype=np.float32))
    writer.add_tensor(PREFIX_VAE + "latent_std", np.array(LATENT_STD, dtype=np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


if __name__ == "__main__":
    main()
