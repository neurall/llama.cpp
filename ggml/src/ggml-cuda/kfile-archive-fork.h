#pragma once
// fork: a release's kernel folders packed solid in one file, kernels/kernels.zst (user 2026-12-27: one zip for every card under GitHub's 2 GiB limit, "just kernels.zst").
// The kernel files of sister cards lie unpacked side by side in one zstd block: 68 MiB where each file of the RTX 30 and 40 packed by itself took 157. Blocks follow one another
// with a table of contents in front, so a card's folder is unpacked at its first start from its own block (kfile-fork.cpp), not from the 9 GB of all cards. For other programs it is
// an ordinary zstd-packed tar. Packed by fork/run.py (pack_kernels)

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

struct ggml_kf_block { uint64_t offset, size; };

// folder ("nv/sm86") -> the block that holds it; empty: no such file, or none of ours
std::map<std::string, ggml_kf_block> ggml_kf_archive_folders(const std::filesystem::path & archive);

// every file of `folder` in its block into the directory `to`, made here; "" or what went wrong (then `to` is gone)
std::string ggml_kf_archive_unpack(const std::filesystem::path & archive, const ggml_kf_block & block, const std::string & folder, const std::filesystem::path & to);

// an NVIDIA kernel file whose ELF is stored as it is, with the ELF packed by zstd, NVIDIA's own form: 113 MiB a card in place of 769, on disk and in the RAM the loader
// holds. Any other content comes back unchanged
std::vector<char> ggml_kf_fatbin_pack(std::vector<char> fatbin);
