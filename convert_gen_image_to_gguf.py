#!/usr/bin/env python3
"""Packs a picture or video model and its VAE into one file for --mmproj: Qwen-Image-2.1, Wan 2.2 TI2V 5B or Wan 2.2 A14B (text or picture to video).

The image model comes from a GGUF, most of its tensors are copied as they are, the VAE from a safetensors file.
The text encoder is a separate model for -m: Qwen3-VL-8B for Qwen-Image-2.1, the encoder of UMT5-XXL for Wan.
The vision encoder of Qwen3-VL-8B (--vision, the mmproj file of that model) joins this file: editing a picture needs it.
Wan 2.2 A14B has two networks: the one for low noise levels comes first, --high-noise names the other one.
A model made for few steps gets its own steps, guidance and noise levels as the defaults of the file.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

if (Path(__file__).parent / "gguf-py").exists():
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf  # noqa: E402
import gguf.gguf_reader  # noqa: E402

gguf.gguf_reader.GGML_MAX_DIMS = 5  # the patch embedding of a video model is a 3D convolution

PREFIX_DIT = "v.gen.dit."
PREFIX_DIT_HIGH = "v.gen.dit_high."
PREFIX_VAE = "v.gen.vae."

# statistics of the latent channels, the image model works on (latent - mean) / std
QWEN_IMAGE_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]
QWEN_IMAGE_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]


WAN_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]
WAN_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]

# of the VAE of Wan 2.1, which Wan 2.2 A14B uses too
WAN_21_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
WAN_21_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]


def level_of(m: re.Match) -> str:
    """The VAE of Wan 2.1 counts the parts of all levels: two blocks and what halves the picture, or three blocks and what doubles it."""
    level, i = divmod(int(m[2]), 3 if m[1] == "down" else 4)
    return f".{m[1]}_blocks.{level}." + (f"{m[1]}sampler." if m[3] in ("resample", "time_conv") else f"resnets.{i}.") + m[3]


# names of the Wan VAE to the ones of Qwen-Image-2.1, which has the same parts
WAN_VAE_NAMES = [
    (r"^conv1\.", "quant_conv."),
    (r"^conv2\.", "post_quant_conv."),
    (r"coder\.conv1\.", "coder.conv_in."),
    (r"coder\.head\.0\.", "coder.norm_out."),
    (r"coder\.head\.2\.", "coder.conv_out."),
    (r"\.middle\.0\.", ".mid_block.resnets.0."),
    (r"\.middle\.1\.", ".mid_block.attentions.0."),
    (r"\.middle\.2\.", ".mid_block.resnets.1."),
    (r"\.downsamples\.(\d+)\.downsamples\.(\d+)\.(resample|time_conv)\b", r".down_blocks.\1.downsampler.\3"),
    (r"\.downsamples\.(\d+)\.downsamples\.(\d+)\.", r".down_blocks.\1.resnets.\2."),
    (r"\.upsamples\.(\d+)\.upsamples\.(\d+)\.(resample|time_conv)\b", r".up_blocks.\1.upsampler.\3"),
    (r"\.upsamples\.(\d+)\.upsamples\.(\d+)\.", r".up_blocks.\1.resnets.\2."),
    (r"\.(down|up)samples\.(\d+)\.(residual|shortcut|resample|time_conv)\b", level_of),
    (r"\.residual\.0\.", ".norm1."),
    (r"\.residual\.2\.", ".conv1."),
    (r"\.residual\.3\.", ".norm2."),
    (r"\.residual\.6\.", ".conv2."),
    (r"\.shortcut\.", ".conv_shortcut."),
]


def read_safetensors(path: Path):
    """Yields the name and the F32 data of each tensor."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n_header = int.from_bytes(raw[:8].tobytes(), "little")
    header = json.loads(raw[8:8 + n_header].tobytes())
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = (8 + n_header + o for o in info["data_offsets"])
        data = raw[begin:end]
        if info["dtype"] == "BF16":
            data = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] in ("F16", "F32"):
            data = data.view(np.float16 if info["dtype"] == "F16" else np.float32).astype(np.float32)
        else:
            raise ValueError(f"{name}: unexpected type {info['dtype']}")
        yield name, data.reshape(info["shape"])


def vae_tensors(path: Path, is_wan: bool):
    """Yields the VAE as 2D convolutions: one over time is split into a kernel for each frame that it reads."""
    for name, data in read_safetensors(path):
        if is_wan:
            for pattern, new in WAN_VAE_NAMES:
                name = re.sub(pattern, new, name)
        elif ".time_conv." in name:
            continue  # joins the frames of a video, a single picture never runs it
        if data.ndim < 4 or not name.endswith(".weight"):
            yield name, data.reshape(-1)
            continue
        half = data.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError(f"{name}: a value does not fit F16")
        if data.ndim == 4:
            yield name, half
        elif data.shape[2] == 1:
            yield name, half[:, :, 0]
        else:
            for i in range(data.shape[2]):
                yield f"{name}.{i}", half[:, :, i]


def add_qwen_image(writer: gguf.GGUFWriter, dit: dict) -> None:
    n_embd = int(dit["img_in.weight"].shape[1])
    writer.add_name("Qwen-Image-2.1")
    writer.add_string("clip.gen.image.projector_type", "qwen_image_2.1")
    writer.add_uint32("clip.gen.image.embedding_length", n_embd)
    writer.add_uint32("clip.gen.image.feed_forward_length", int(dit["transformer_blocks.0.img_mlp.out.weight"].shape[0]))
    writer.add_uint32("clip.gen.image.block_count", 1 + max(int(name.split(".")[1]) for name in dit if name.startswith("transformer_blocks.")))
    writer.add_uint32("clip.gen.image.attention.head_count", n_embd // int(dit["transformer_blocks.0.attn.norm_q.weight"].shape[0]))
    writer.add_uint32("clip.gen.image.projection_dim", int(dit["txt_in.in_layer.weight"].shape[0]))
    for name, t in dit.items():
        writer.add_tensor(PREFIX_DIT + name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)


def add_wan_network(writer: gguf.GGUFWriter, dit: dict, prefix: str) -> None:
    for name, t in dit.items():
        if name == "patch_embedding.weight":
            # a matrix over the values of a token, in the order that the model gives them out: row, column, channel
            data = np.array(t.data, dtype=np.float32)
            if data.ndim != 5 or data.shape[2] != 1:
                raise ValueError(f"{name}: unexpected shape {data.shape}")
            data = data[:, :, 0].transpose(0, 2, 3, 1)
            writer.add_tensor(prefix + name, np.ascontiguousarray(data.reshape(data.shape[0], -1)))
        elif name.endswith((".bias", "modulation")) or "norm" in name:
            writer.add_tensor(prefix + name, np.array(t.data, dtype=np.float32))
        else:
            writer.add_tensor(prefix + name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)


def add_wan(writer: gguf.GGUFWriter, dit: dict) -> None:
    n_embd = int(dit["patch_embedding.bias"].shape[0])
    writer.add_name("Wan")
    writer.add_string("clip.gen.image.projector_type", "wan")
    writer.add_uint32("clip.gen.image.embedding_length", n_embd)
    writer.add_uint32("clip.gen.image.feed_forward_length", int(dit["blocks.0.ffn.0.weight"].shape[1]))
    writer.add_uint32("clip.gen.image.block_count", 1 + max(int(name.split(".")[1]) for name in dit if name.startswith("blocks.")))
    writer.add_uint32("clip.gen.image.attention.head_count", n_embd // 128)  # the head size of all Wan models, no tensor shows it
    writer.add_uint32("clip.gen.image.projection_dim", int(dit["text_embedding.0.weight"].shape[0]))
    add_wan_network(writer, dit, PREFIX_DIT)


def read_dit(path: Path) -> dict:
    return {t.name.removeprefix("model.diffusion_model."): t for t in gguf.GGUFReader(path).tensors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dit", type=Path, help="image or video model, GGUF")
    parser.add_argument("vae", type=Path, help="VAE of the model, safetensors")
    parser.add_argument("outfile", type=Path, help="file to write")
    parser.add_argument("--high-noise", type=Path, help="second network of Wan 2.2 A14B, for the high noise levels, GGUF")
    parser.add_argument("--boundary", type=float, help="noise level from which on the second network runs, default 0.9 for picture to video, else 0.875")
    parser.add_argument("--vision", type=Path, help="vision encoder of Qwen3-VL-8B, GGUF")
    parser.add_argument("--steps", type=int, help="default steps")
    parser.add_argument("--cfg-scale", type=float, help="default guidance scale, 1 = off")
    parser.add_argument("--flow-shift", type=float, help="default shift of the noise levels")
    parser.add_argument("--schedule", help="default schedule")
    parser.add_argument("--model-index", type=Path, help="model_index.json whose sample_sigmas are the noise levels of the steps")
    args = parser.parse_args()
    if args.outfile.exists():
        sys.exit(f"{args.outfile} exists already")

    dit = read_dit(args.dit)
    is_wan = "patch_embedding.weight" in dit
    sigmas = json.loads(args.model_index.read_text())["sample_sigmas"] if args.model_index else None
    if sigmas and args.steps not in (None, len(sigmas)):
        sys.exit(f"{len(sigmas)} noise levels do not fit {args.steps} steps")

    writer = gguf.GGUFWriter(args.outfile, "clip")
    writer.add_type("mmproj")
    writer.add_bool("clip.has_gen_image_encoder", True)
    writer.add_float32("clip.gen.image.attention.layer_norm_epsilon", 1e-6)
    if steps := args.steps or (len(sigmas) if sigmas else 0):
        writer.add_uint32("clip.gen.image.sampling.steps", steps)
    if sigmas:
        writer.add_array("clip.gen.image.sampling.sigmas", [float(s) for s in sigmas])
    if (cfg_scale := args.cfg_scale or (5.0 if is_wan else None)):
        writer.add_float32("clip.gen.image.sampling.cfg_scale", cfg_scale)
    if (flow_shift := args.flow_shift or (5.0 if is_wan else None)):
        writer.add_float32("clip.gen.image.sampling.flow_shift", flow_shift)
    if args.schedule:
        writer.add_string("clip.gen.image.sampling.schedule", args.schedule)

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

    (add_wan if is_wan else add_qwen_image)(writer, dit)
    if args.high_noise:
        high = read_dit(args.high_noise)
        if not is_wan or {n: tuple(t.shape) for n, t in high.items()} != {n: tuple(t.shape) for n, t in dit.items()}:
            sys.exit(f"{args.high_noise} is not the second network of {args.dit}")
        add_wan_network(writer, high, PREFIX_DIT_HIGH)
        # the network of picture to video reads more channels than it gives out
        writer.add_float32("clip.gen.image.sampling.boundary", args.boundary or (0.9 if dit["patch_embedding.weight"].shape[3] > 16 else 0.875))
    n_channels = 0
    for name, data in vae_tensors(args.vae, is_wan):
        writer.add_tensor(PREFIX_VAE + name, data)
        n_channels = data.shape[0] if name == "post_quant_conv.weight" else n_channels
    mean, std = (QWEN_IMAGE_MEAN, QWEN_IMAGE_STD) if not is_wan else (WAN_21_MEAN, WAN_21_STD) if n_channels == 16 else (WAN_MEAN, WAN_STD)
    writer.add_tensor(PREFIX_VAE + "latent_mean", np.array(mean, dtype=np.float32))
    writer.add_tensor(PREFIX_VAE + "latent_std", np.array(std, dtype=np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()


if __name__ == "__main__":
    main()
