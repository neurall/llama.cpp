#pragma once

#include "ggml-cpp.h"
#include "gguf.h"

#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

// The files of a picture or video model as they are published: its network (GGUF), a second one for the high noise levels, its VAE (safetensors).
// They are read as one model file with the names and settings of a packed one (--mmproj), which is such a list with one entry.
// Most weights are read as they lie in their file, the few of another layout are converted while they are read.
// LoRAs are more entries of the list, FILE or FILE:STRENGTH: their matrices are added to the weights once these are read, a step costs nothing more
struct mtmd_parts {
    struct file {
        std::string path;
        size_t at, size; // the files lie one behind the other: offsets count from the begin of the first one
    };
    struct made { // a tensor that is converted
        enum layout { FLAT, PATCHES, FRAME, NORMED, NVFP4, AROUND }; // AROUND: a kernel over space, outputs x inputs x 27, becomes outputs x 27 x inputs
        std::string path;                       // safetensors or GGUF
        size_t      from   = 0;                 // in that file
        ggml_type   type   = GGML_TYPE_F32;     // there
        layout      how    = FLAT;
        std::vector<int64_t> shape;             // there, the slowest dimension first
        size_t      scales = 0;                 // I8, F8_E4M3: where the scales of its rows begin (one_scale: of all rows), 0: none. NORMED: where the lengths of its slowest dimension begin, in the type of the tensor. NVFP4: where its tiled scales begin; the shape is experts, outputs, inputs
        int64_t     turned = 0;                 // I8: the values of a row were turned in groups of so many (convrot-fork.h), 0: were not
        ggml_type   scales_type = GGML_TYPE_F32; // I8, F8_E4M3
        bool        one_scale = false;
        int64_t     frame  = 0;                 // FRAME: the part of a kernel over time that reads this frame
        std::vector<float> values;              // or no file: the values themselves
        std::vector<made> more;                 // tensors of the same shape that lie behind it in the result
        ggml_type   to     = GGML_TYPE_F32;
        size_t size() const;                    // of the result, in bytes
        std::vector<uint8_t> bytes() const;
        bool by_rows() const;                   // the same a few rows at a time: a large matrix is not in RAM three more times while it is converted
        void rows(const std::function<void(const uint8_t * data, size_t at, size_t n)> & take) const;
        std::vector<float> row_scales(std::ifstream & f) const;
    };

    struct mix { // of a LoRA, for one tensor: strength * up * down is added to it
        made  down, up;
        float strength;
    };
    struct mixed {
        ggml_type type;                         // of the tensor
        int64_t   n_row, n_rows;                // values of an output, outputs
        std::vector<mix> of;
        void add_to(std::vector<uint8_t> & data) const;
    };

    std::vector<file> files;
    std::map<size_t, made> converted;           // by offset, behind the last file
    std::map<size_t, mixed> mixes;              // by offset
    size_t size = 0;                            // of all
    gguf_context_ptr gguf;                      // settings, names and types of the tensors; their offsets only when it is one file
    ggml_context_ptr meta;
    std::map<std::string, size_t> offsets;
    std::string tokenizer_json;                 // of a text encoder that only its picture model runs
    std::string tokenizer_file;                 // or the file that has it
    std::map<std::string, std::string> full;    // the names that were too long, by what they are here

    // fills tensors past the page cache: pairs of a tensor and its offset. Throws when a file cannot be read
    void read(const std::vector<std::pair<ggml_tensor *, size_t>> & tensors, ggml_backend_dev_t dev) const;

    // what of all this has to lie in RAM: each converted tensor, and the stretches of the files that are used as they are. What is converted is not there a second time
    struct piece { size_t at, size, to; };      // at: offset as above, to: its place when only the pieces lie there, on the same page grid
    std::vector<piece> pieces() const;          // by offset
};

// The name that a tensor has here: ggml holds 63 characters, published models have longer ones. A longer one keeps its begin, its layer number and its end around a sum of the rest,
// the same in all layers. Whoever stores a tensor and whoever looks for one asks here, so no model needs short names of its own
std::string mtmd_tensor_name(const std::string & full);

// list: files with commas between them. Throws what is missing or not known, and a LoRA that fits no weight
mtmd_parts mtmd_parts_open(const std::string & list);

// what -m names, in any order: the text model and the rest for mtmd_parts_open
struct mtmd_models_given { std::string text, media; int n_media = 0; bool own_text = false; }; // n_media: without the LoRAs. own_text: a text encoder is among media
mtmd_models_given mtmd_models_sort(const std::string & list);
// what the files of -m make beside text: a picture or clip, or speech (its text model writes no chat). Files that cannot be read make nothing
enum mtmd_makes { MTMD_MAKES_TEXT, MTMD_MAKES_PICTURES, MTMD_MAKES_SPEECH };
mtmd_makes mtmd_models_make(const std::string & list);
// what one file is. OWN_TEXT: a text encoder that only its picture model runs. PACKED: a GGUF of the kind "clip", TO_ROWS: between a text model and a network. Throws when it cannot be read
enum mtmd_file_kind { MTMD_FILE_TEXT, MTMD_FILE_NETWORK, MTMD_FILE_VAE, MTMD_FILE_PACKED, MTMD_FILE_TO_ROWS, MTMD_FILE_TEXT_TO_ROWS, MTMD_FILE_SOUND, MTMD_FILE_LORA, MTMD_FILE_UPSCALER, MTMD_FILE_OWN_TEXT, MTMD_FILE_OBJECT, MTMD_FILE_UNKNOWN };
mtmd_file_kind mtmd_file_kind_of(const std::string & path);
// a wav, mp3 or flac as one channel of this rate; false when it is none
bool mtmd_sound_fork(const unsigned char * data, size_t size, int rate, std::vector<float> & pcm);
// how many times larger the network or the decoder of an upscaler makes a picture, 0 = the file is of none
int mtmd_upscaler_scale(const std::string & path);
bool mtmd_upscaler_alone(const std::string & path); // it is one file, without a decoder
bool mtmd_models_upscale(const std::string & list); // the files of -m are an upscaler

// what a model does when nothing is asked for, read from its files before they are loaded. 0 or "": it has no such thing, or decides it by the size
struct mtmd_model_defaults {
    std::string makes; // picture, clip, song, larger or object
    int   width = 0, height = 0, n_frames = 0, n_steps = 0;
    double fps = 0.0;
    std::vector<int> scales; // how many times larger it can make a picture
    float cfg_scale = 0.0f, flow_shift = 0.0f;
    std::string sampler, schedule;
};
mtmd_model_defaults mtmd_models_defaults(const std::string & list); // throws like mtmd_parts_open
// of the kind of model that has this name in its files. own: the size that they tell, or 0
void mtmd_model_size_default(const std::string & kind, bool one_frame, int own, int & width, int & height, int & n_frames);

// whether a 3D model reads the picture before the last norm that its DINOv3 learned: TRELLIS and Kandinsky3D do, Direct3D and Idol read it behind it
inline bool mtmd_eye_without_norm(const std::string & part, bool lattice) { return part == "eye" || (lattice && part == "eye_large"); }
std::string mtmd_object_part(const std::string & path); // which of the parts of a 3D model a file is, "" = none
bool mtmd_models_bones(const std::string & list);   // they give a mesh its bones
bool mtmd_models_motion(const std::string & list);  // they make a body that moves of a clip
bool mtmd_models_told(const std::string & list);    // they make a figure that moves of a sentence
bool mtmd_models_object(const std::string & list);  // they make a 3D object from a picture

// the steps that a model or LoRA was made for, when its name says that they are few: 4 for ..._4step..., turbo, lightning and lcm alone, 0 = the name says nothing
int mtmd_few_steps(const std::string & path);
// Wan 2.2 5B Turbo goes to the end in each step and back with new noise. With an ordinary sampler a grid of bars lies over its clips. list: files with commas between them
bool mtmd_wan_new_noise(const std::string & list);

// models with two networks have a file for high and one for low noise levels, the names differ in that word alone.
// 1 = high, -1 = low, 0 = the name says nothing
int mtmd_noise_level(const std::string & path);
// frames a second of the clips that a model learned from. wan_patches: the first matrix of a Wan network, null for another model
double mtmd_model_fps(bool magi, const ggml_tensor * wan_patches);
// the tensors of a safetensors file by name, each with the length of its rows. Throws for another file
std::map<std::string, int64_t> mtmd_safetensors_rows(const std::string & path);
// the name of the other file
std::string mtmd_noise_other(const std::string & path);
// the same for files that are given for a model with two networks: -mh, -ml, -lorah and -loral say it (lora: which of them). Else the name, less strictly: my-style_HIGH,
// and style-H when its partner style-L is among all that are given. other: its partner by name, "" = none
int mtmd_noise_of(const std::string & path, bool lora, const std::vector<std::string> & all, std::string & other);
