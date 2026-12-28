#pragma once

#include "ggml-cpp.h"
#include "gguf.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// The files of a picture or video model as they are published: its network (GGUF), a second one for the high noise levels, its VAE (safetensors).
// They are read as one model file with the names and settings of a packed one (--mmproj), which is such a list with one entry.
// Most weights are read as they lie in their file, the few of another layout are converted while they are read
struct mtmd_parts {
    struct file {
        std::string path;
        size_t at, size; // the files lie one behind the other: offsets count from the begin of the first one
    };
    struct made { // a tensor that is converted
        enum layout { FLAT, PATCHES, FRAME };
        std::string path;                       // safetensors or GGUF
        size_t      from   = 0;                 // in that file
        ggml_type   type   = GGML_TYPE_F32;     // there
        layout      how    = FLAT;
        std::vector<int64_t> shape;             // there, the slowest dimension first
        int64_t     frame  = 0;                 // FRAME: the part of a kernel over time that reads this frame
        std::vector<float> values;              // or no file: the values themselves
        ggml_type   to     = GGML_TYPE_F32;
        size_t size() const;                    // of the result, in bytes
        std::vector<uint8_t> bytes() const;
    };

    std::vector<file> files;
    std::map<size_t, made> converted;           // by offset, behind the last file
    size_t size = 0;                            // of all
    gguf_context_ptr gguf;                      // settings, names and types of the tensors; their offsets only when it is one file
    ggml_context_ptr meta;
    std::map<std::string, size_t> offsets;

    // fills tensors past the page cache: pairs of a tensor and its offset. Throws when a file cannot be read
    void read(const std::vector<std::pair<ggml_tensor *, size_t>> & tensors, ggml_backend_dev_t dev) const;
};

// list: files with commas between them. Throws what is missing or not known
mtmd_parts mtmd_parts_open(const std::string & list);

// what -m names, in any order: the text model and the rest for mtmd_parts_open
struct mtmd_models_given { std::string text, media; };
mtmd_models_given mtmd_models_sort(const std::string & list);

// models with two networks have a file for high and one for low noise levels, the names differ in that word alone.
// 1 = high, -1 = low, 0 = the name says nothing
int mtmd_noise_level(const std::string & path);
// the name of the other file
std::string mtmd_noise_other(const std::string & path);
