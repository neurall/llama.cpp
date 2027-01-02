#ifndef MTMD_H
#define MTMD_H

#include "ggml.h"
#include "llama.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
#include <map>
#include <string>
#include <vector>
#include <cinttypes>
#include <memory>
#endif

/**
 * libmtmd: A library for multimodal support in llama.cpp.
 *
 * WARNING: This API is experimental and subject to many BREAKING CHANGES.
 *          Issues related to API usage may receive lower priority support.
 *
 * For the usage, see an example in mtmd-cli.cpp
 *
 * For contributors:
 * - Make sure the C API is aligned with the libllama C API (as in llama.h)
 * - Do not include model name (e.g., qwen, gemma) in the API, use generic terms instead
 * - Keep the API minimal, do not expose internal details unless necessary
 *
 * IMPORTANT: The mtmd module does NOT accept pull requests that are fully or predominantly AI-generated.
 * We encourage human contributors to ensure the quality and reliability of the codebase.
 */

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define MTMD_API __declspec(dllexport)
#        else
#            define MTMD_API __declspec(dllimport)
#        endif
#    else
#        define MTMD_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define MTMD_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum mtmd_input_chunk_type {
    MTMD_INPUT_CHUNK_TYPE_TEXT,
    MTMD_INPUT_CHUNK_TYPE_IMAGE,
    MTMD_INPUT_CHUNK_TYPE_AUDIO,
    MTMD_INPUT_CHUNK_TYPE_COUNT, // for validation
};

// how the frames and timestamps of a video are laid out in the prompt
enum mtmd_video_template {
    MTMD_VIDEO_TEMPLATE_DEFAULT,      // "Video:" prefix, then a "[XmY.YYs]" timestamp every N ms
    MTMD_VIDEO_TEMPLATE_LFM3,         // "<X.X seconds>" before every group of 2 frames
    MTMD_VIDEO_TEMPLATE_LFM3_OMNI,    // same as LFM3, then the soundtrack of each group, as an audio bitmap after its frames
    MTMD_VIDEO_TEMPLATE_QWEN3VL,      // "<X.X seconds>" before every group of 2 frames, no markers around the whole video
    MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER, // "<|vid_start|>Time: X.Xs<pair><|vid_frame_separator|>...<|vid_end|>" (first-frame ts, float32 linspace trunc)
};

// opaque types
struct mtmd_context;
struct mtmd_bitmap;
struct mtmd_image_tokens;
struct mtmd_input_chunk;
struct mtmd_input_chunks;
struct mtmd_batch;
struct mtmd_gen_state;

struct mtmd_input_text {
    const char * text;
    size_t text_len;
    bool add_special;
    bool parse_special;
};

struct mtmd_input_part {
    // only text or bitmap can be set, not both
    const struct mtmd_input_text * text;
    const struct mtmd_bitmap * bitmap;
};


//
// C API
//

typedef struct mtmd_context      mtmd_context;
typedef struct mtmd_bitmap       mtmd_bitmap;
typedef struct mtmd_image_tokens mtmd_image_tokens;
typedef struct mtmd_input_chunk  mtmd_input_chunk;
typedef struct mtmd_input_chunks mtmd_input_chunks;
typedef struct mtmd_input_text   mtmd_input_text;
typedef struct mtmd_input_part   mtmd_input_part;
typedef struct mtmd_batch        mtmd_batch;
typedef struct mtmd_gen_state    mtmd_gen_state;

typedef bool (*mtmd_progress_callback)(float progress, void * user_data);

struct mtmd_context_params {
    bool use_gpu;
    ggml_backend_dev_t device;
    bool print_timings;
    int n_threads;
    const char * image_marker; // deprecated, use media_marker instead
    const char * media_marker;
    enum llama_flash_attn_type flash_attn_type;
    bool warmup; // whether to run a warmup encode pass after initialization

    // limit number of image tokens, only for vision models with dynamic resolution
    int image_min_tokens; // minimum number of tokens for image input (default: read from metadata)
    int image_max_tokens; // maximum number of tokens for image input (default: read from metadata)

    // callback function passed over to mtmd proper
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    // batching params
    int32_t batch_max_tokens; // maximum number of output tokens in a batch
                              // (note: this is not a hard-limit, the first image will always be added even if it exceeds this limit)
                              // (default: 1024)

    // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
    // If the provided progress_callback returns true, model loading continues.
    // If it returns false, model loading is immediately aborted.
    mtmd_progress_callback progress_callback;
    void * progress_callback_user_data;
};

MTMD_API const char * mtmd_default_marker(void);

MTMD_API struct mtmd_context_params mtmd_context_params_default(void);

// initialize the mtmd context
// return nullptr on failure
MTMD_API mtmd_context * mtmd_init_from_file(const char * mmproj_fname,
                                            const struct llama_model * text_model,
                                            const struct mtmd_context_params ctx_params);

MTMD_API void mtmd_free(mtmd_context * ctx);

// whether we need to set non-causal mask before llama_decode
// if chunk is nullptr, we assume the default case where chunk is an image chunk
MTMD_API bool mtmd_decode_use_non_causal(const mtmd_context * ctx, const mtmd_input_chunk * chunk);

// whether the current model use M-RoPE for llama_decode
MTMD_API bool mtmd_decode_use_mrope(const mtmd_context * ctx);

// whether the current model supports vision input
MTMD_API bool mtmd_support_vision(const mtmd_context * ctx);

// whether the current model supports audio input
MTMD_API bool mtmd_support_audio(const mtmd_context * ctx);

// get audio sample rate in Hz, for example 16000 for Whisper
// return -1 if audio is not supported
MTMD_API int mtmd_get_audio_sample_rate(const mtmd_context * ctx);

// recommended video input for the current model, given the source video
// fields set to 0 mean "no preference, use the caller's default"
struct mtmd_video_config {
    enum mtmd_video_template tmpl;
    float   fps;          // frame sampling rate
    int32_t n_frames;     // number of frames to sample
    int32_t frame_width;  // size to resize the frames to
    int32_t frame_height;
};
// src_n_frames and src_fps can be <= 0 if unknown
MTMD_API struct mtmd_video_config mtmd_get_video_config(const mtmd_context * ctx,
                                                        int32_t src_width, int32_t src_height,
                                                        int32_t src_n_frames, float src_fps);

// get the current marker string
MTMD_API const char * mtmd_get_marker(const mtmd_context * ctx);

// mtmd_bitmap
//
// if bitmap is image:
//     length of data must be nx * ny * 3
//     the data is in RGBRGBRGB... format
//     note: some video-capable models (i.e. qwen-vl) can merge consecutive bitmaps
//           into one chunk; mtmd_tokenize() handles this, but remember to set
//           mtmd_bitmap_set_mergeable(true) and mtmd_bitmap_set_is_video(true) for every frame
// if bitmap is audio:
//     length of data must be n_samples * sizeof(float)
//     the data is in float format (PCM F32)
// if bitmap is voice (see mtmd_gen_audio_get_voice()):
//     nx = n_embd, ny = number of rows, data is F32 rows (can be empty), id is the voice name
//
// if data == nullptr:
//     the bitmap is considered "empty", and will be treated as a placeholder for counting tokens
//     you can pass the bitmap via mtmd_tokenize(), then call mtmd_*_get_n_tokens() to count the tokens
//     note: passing a placeholder bitmap to mtmd_encode() will return an error
MTMD_API mtmd_bitmap *         mtmd_bitmap_init           (uint32_t nx, uint32_t ny, const unsigned char * data);
MTMD_API mtmd_bitmap *         mtmd_bitmap_init_from_audio(size_t n_samples,         const float         * data);
MTMD_API uint32_t              mtmd_bitmap_get_nx     (const mtmd_bitmap * bitmap);
MTMD_API uint32_t              mtmd_bitmap_get_ny     (const mtmd_bitmap * bitmap);
MTMD_API const unsigned char * mtmd_bitmap_get_data   (const mtmd_bitmap * bitmap);
MTMD_API size_t                mtmd_bitmap_get_n_bytes(const mtmd_bitmap * bitmap);
MTMD_API bool                  mtmd_bitmap_is_audio   (const mtmd_bitmap * bitmap);
MTMD_API bool                  mtmd_bitmap_is_voice   (const mtmd_bitmap * bitmap);
MTMD_API void                  mtmd_bitmap_free       (mtmd_bitmap * bitmap);
// bitmap ID is optional, but useful for KV cache tracking
// these getters/setters are dedicated functions, so you can for example calculate the hash of the image based on mtmd_bitmap_get_data()
MTMD_API const char * mtmd_bitmap_get_id(const mtmd_bitmap * bitmap);
MTMD_API void         mtmd_bitmap_set_id(mtmd_bitmap * bitmap, const char * id);
// if true, this bitmap can be merged (temporal merge) with an adjacent mergeable bitmap by certain video input models
MTMD_API void         mtmd_bitmap_set_mergeable(mtmd_bitmap * bitmap, bool mergeable);
// on a frame: video frames must be both mergeable and is_video
// on a lazy bitmap: the expanded chunks are one video, wrapped by the model's video begin/end tokens
//                   with MTMD_VIDEO_TEMPLATE_LFM3_OMNI, its audio bitmaps are the pieces of one soundtrack, in order
MTMD_API void         mtmd_bitmap_set_is_video(mtmd_bitmap * bitmap, bool is_video);
// transcript of an audio bitmap is optional, some TTS models use it to clone the speaker voice more closely (--tts-speaker-text)
MTMD_API void         mtmd_bitmap_set_transcript(mtmd_bitmap * bitmap, const char * transcript);

// mtmd_bitmap lazy
//
// this is a special bitmap that:
// - does not hold the actual data
// - can be expanded into one or more chunks (either media to text chunks)
// user must provide a callback to fill in the data when mtmd_tokenize() is called
// this is useful for large video inputs:
// - allow reading video frame by frame, without loading the entire video into memory
// - allow tracking the whole video with a single ID (for example, the file hash)

// set (*out_bitmap) to non-nullptr to emit a bitmap chunk; it will be freed automatically
// set (*out_text) to non-nullptr to emit a text chunk; it must be heap-allocated, null-terminated and will be freed automatically
// either out_bitmap or out_text can be set, but not both
// out_bitmap cannot be another lazy bitmap (no nested lazy allowed)
// return value:
//    0 on success
//   -1 on EOF (signal to mtmd_tokenize to move on)
//   -2 on error (signal to mtmd_tokenize to abort)
typedef int(* mtmd_bitmap_lazy_callback)(
    size_t chunk_idx,
    void * user_data,
    mtmd_bitmap ** out_bitmap,
    char ** out_text);

MTMD_API mtmd_bitmap * mtmd_bitmap_init_lazy(const mtmd_context * ctx,
                                             const char * id, // usually set to file hash
                                             void * user_data,
                                             mtmd_bitmap_lazy_callback callback);

// mtmd_input_chunks
//
// this is simply a list of mtmd_input_chunk
// the elements can only be populated via mtmd_tokenize()
MTMD_API mtmd_input_chunks *      mtmd_input_chunks_init(void);
MTMD_API size_t                   mtmd_input_chunks_size(const mtmd_input_chunks * chunks);
MTMD_API const mtmd_input_chunk * mtmd_input_chunks_get (const mtmd_input_chunks * chunks, size_t idx);
MTMD_API void                     mtmd_input_chunks_free(mtmd_input_chunks * chunks);

// mtmd_input_chunk
//
// the instance will be constructed via mtmd_tokenize()
// it will be freed along with mtmd_input_chunks
MTMD_API enum mtmd_input_chunk_type mtmd_input_chunk_get_type        (const mtmd_input_chunk * chunk);
MTMD_API const llama_token *        mtmd_input_chunk_get_tokens_text (const mtmd_input_chunk * chunk, size_t * n_tokens_output);
MTMD_API const mtmd_image_tokens *  mtmd_input_chunk_get_tokens_image(const mtmd_input_chunk * chunk);
MTMD_API size_t                     mtmd_input_chunk_get_n_tokens    (const mtmd_input_chunk * chunk);
// returns nullptr for ID on text chunk
MTMD_API const char *               mtmd_input_chunk_get_id          (const mtmd_input_chunk * chunk);
// number of temporal positions (equals to max(t,h,w) for M-RoPE; equals to n_tokens otherwise)
MTMD_API llama_pos                  mtmd_input_chunk_get_n_pos       (const mtmd_input_chunk * chunk);

// in case you want to use custom logic to handle the chunk (i.e. KV cache management)
// you can move the chunk ownership to your own code by copying it
// remember to free the chunk when you are done with it
MTMD_API mtmd_input_chunk * mtmd_input_chunk_copy(const mtmd_input_chunk * chunk);
MTMD_API void               mtmd_input_chunk_free(mtmd_input_chunk * chunk);

// similar to mtmd_input_chunk_copy, but returns a placeholder chunk
MTMD_API mtmd_input_chunk * mtmd_input_chunk_get_placeholder(const mtmd_input_chunk * chunk);

// save/load an input chunk to/from a buffer (useful for KV save/load)
// important: only chunk's metadata will be saved, the actual image/audio data will not be saved
// the loaded chunk will always be a placeholder, cannot be used for mtmd_encode() or mtmd_batch_encode()
// out_buf can be nullptr (to query expected_out_len)
// returns 0 on success, non-zero on failure
MTMD_API int32_t            mtmd_input_chunk_save(const mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len);
// returns nullptr on failure
MTMD_API mtmd_input_chunk * mtmd_input_chunk_load(const char * buf, size_t len);


// mtmd_image_tokens
//
// the instance will be constructed via mtmd_tokenize()
// it will be freed along with mtmd_input_chunk
MTMD_API size_t       mtmd_image_tokens_get_n_tokens(const mtmd_image_tokens * image_tokens); // TODO: deprecate
MTMD_API const char * mtmd_image_tokens_get_id      (const mtmd_image_tokens * image_tokens); // TODO: deprecate
// number of temporal positions (equals to max(t,h,w) for M-RoPE; equals to n_tokens otherwise)
MTMD_API llama_pos    mtmd_image_tokens_get_n_pos   (const mtmd_image_tokens * image_tokens); // TODO: deprecate

DEPRECATED(MTMD_API size_t mtmd_image_tokens_get_nx(const mtmd_image_tokens * image_tokens),
           "use mtmd_image_tokens_get_decoder_pos() instead");
DEPRECATED(MTMD_API size_t mtmd_image_tokens_get_ny(const mtmd_image_tokens * image_tokens),
           "use mtmd_image_tokens_get_decoder_pos() instead");

struct mtmd_decoder_pos {
    uint32_t t;
    uint32_t x;
    uint32_t y;
    uint32_t z; // unused for now, reserved for future use
};
// get position for decoder attention, to be used by M-RoPE models
// i is the index of the embedding token, ranging from 0 to mtmd_image_tokens_get_n_tokens() - 1
// pos_0 is the absolute position of the first token
// return relative position (for example, embedding 0 will have position (0, 0, 0); remember to adjust it to the current absolute position)
MTMD_API struct mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(const mtmd_image_tokens * image_tokens, llama_pos pos_0, size_t i);

// tokenize an input text prompt and a list of bitmaps (image/audio)
// the prompt must have the input media marker (default: "<__media__>") in it
// the default marker is defined by mtmd_default_marker()
// the marker will be replaced with the media chunk
// for example:
//   "here is an image: <__media__>\ndescribe it in detail."
//   this will gives 3 chunks:
//   1. "here is an image: <start_of_image>"
//   2. (image/audio tokens)
//   3. "<end_of_image>\ndescribe it in detail."
// number of bitmaps must be equal to the number of markers in the prompt
// this function is thread-safe (shared ctx)
// return values:
//   0 on success
//   1 on number of bitmaps not matching the number of markers
//   2 on media preprocessing error
MTMD_API int32_t mtmd_tokenize(const mtmd_context * ctx,
                               mtmd_input_chunks * output,
                               const mtmd_input_text * text,
                               const mtmd_bitmap * const * bitmaps,
                               size_t n_bitmaps);

// same as mtmd_tokenize(), but takes an array of mtmd_input_part
// use cases:
// - when you don't want to use media markers (they will be tokenized as normal text)
// - when you want to control parse_special for each text part
// note: per-part add_special will be ignored
// return 1 if a part has both text and bitmap set (or neither)
MTMD_API int32_t mtmd_tokenize_from_parts(const mtmd_context * ctx,
                                          mtmd_input_chunks * output,
                                          const mtmd_input_part * const * parts,
                                          size_t n_parts,
                                          bool add_special);

DEPRECATED(MTMD_API int32_t mtmd_encode(mtmd_context * ctx, const mtmd_image_tokens * image_tokens),
           "use mtmd_encode_chunk() instead");

// text chunk will be ignored silently, only media chunk will be encoded
// the output is stored in ctx: do not call it from several threads at once
// returns 0 on success
// returns 1 on generic error
MTMD_API int32_t mtmd_encode_chunk(mtmd_context * ctx,
                                   const mtmd_input_chunk * chunk);

// get output embeddings from the last encode pass
// the reading size (in bytes) is equal to:
// llama_model_n_embd_inp(model) * mtmd_input_chunk_get_n_tokens(chunk) * sizeof(float)
MTMD_API float * mtmd_get_output_embd(mtmd_context * ctx);


// batch encoding API
// chunks are not owned by the batch, they will not be freed by mtmd_batch_free()
// batch is valid for a given context, cannot be shared across contexts
MTMD_API mtmd_batch * mtmd_batch_init(mtmd_context * ctx);
MTMD_API void         mtmd_batch_free(mtmd_batch * batch);
MTMD_API void         mtmd_batch_clear(mtmd_batch * batch);

// only media chunks are allowed, text chunks will be rejected
// returns 0 on success
// returns 1 on generic error
// returns 2 if the batch is too large (chunk won't be added)
// returns 3 if it cannot be batched with the existing chunks in the batch
MTMD_API int32_t mtmd_batch_add_chunk(mtmd_batch * batch, const mtmd_input_chunk * chunk);

// thread-safe, the output is stored in the batch
// returns 0 on success
// returns 1 on generic error
MTMD_API int32_t mtmd_batch_encode(mtmd_batch * batch);

// get the output on the host, valid until the batch is modified or freed
MTMD_API float * mtmd_batch_get_output_embd(mtmd_batch * batch, const mtmd_input_chunk * chunk);

// append n_tokens encoded rows starting at offset in chunk, including their positions
// pos is the start of the whole chunk, even when offset > 0
// return the first index in dst, or a negative error without changing dst
MTMD_API int32_t mtmd_batch_transfer_output(mtmd_batch * batch,
                                             const mtmd_input_chunk * chunk,
                                             struct llama_batch_ext * dst,
                                             llama_seq_id seq_id,
                                             llama_pos pos,
                                             int32_t offset,
                                             int32_t n_tokens);


// Set callback for all future logging events.
// If this is not called, or NULL is supplied, everything is output on stderr.
MTMD_API void mtmd_log_set(ggml_log_callback log_callback, void * user_data);

// EXPERIMENTAL API to get mmproj's capabilities without initializing the full context
// This is only intended to be used by llama-server, breaking changes is expected
struct mtmd_caps {
    bool inp_vision;
    bool inp_audio;
    bool gen_audio;
};
MTMD_API struct mtmd_caps mtmd_get_cap_from_file(const char * mmproj_fname);

/////////////////////////////////////////
// EXPERIMENTAL API for realtime audio input, subjected to breaking changes
//
// a stream turns incoming PCM into decoder-ready embedding rows, one row per decoder position
// it keeps the encoder state between calls, so audio can be fed as it arrives
// how text tokens are mixed into the rows is a model detail hidden inside the stream
// the text model given to mtmd_init_from_file() is required

// whether the current model supports mtmd_audio_stream
MTMD_API bool mtmd_support_audio_stream(const mtmd_context * ctx);

struct mtmd_audio_stream;
typedef struct mtmd_audio_stream mtmd_audio_stream;

struct mtmd_audio_stream_params {
    int32_t step_ms; // audio encoded per encoder call, rounded up to the model step (default: 320)

    // tokens that open the stream, they go out with the first rows (default: none)
    // with the prompt of its "asr" chat template, LFM3-Audio transcribes live
    const llama_token * prompt;
    size_t              n_prompt;
};
MTMD_API struct mtmd_audio_stream_params mtmd_audio_stream_params_default(void);

// returns nullptr on failure
MTMD_API mtmd_audio_stream * mtmd_audio_stream_init(mtmd_context * ctx, struct mtmd_audio_stream_params params);
MTMD_API void                mtmd_audio_stream_free(mtmd_audio_stream * stream);

// samples are PCM F32 at mtmd_get_audio_sample_rate()
// returns 0 on success, 1 if the stream has ended
MTMD_API int32_t mtmd_audio_stream_push(mtmd_audio_stream * stream, const float * samples, size_t n_samples);

// pad the stream so that all pending rows can be produced
// end = false: the stream stays open (use it on a pause, to get a partial transcript)
// end = true:  no more push() is accepted
// thread-safe across streams
// returns 0 on success, 1 if the stream has ended
MTMD_API int32_t mtmd_audio_stream_flush(mtmd_audio_stream * stream, bool end);

// produce the next decoder rows
// last_token is the token sampled from the previous row, LLAMA_TOKEN_NULL before the first sample
// thread-safe across streams
// return value:
//   > 0 number of rows ready, read them with mtmd_audio_stream_get_output_embd()
//   0   more audio is needed
//   -1  end of stream, nothing more will be produced
//   -2  error
MTMD_API int32_t mtmd_audio_stream_step(mtmd_audio_stream * stream, llama_token last_token);

// rows of the last step, the reading size (in bytes) is n_rows * llama_model_n_embd_inp(model) * sizeof(float)
MTMD_API const float * mtmd_audio_stream_get_output_embd(const mtmd_audio_stream * stream);

// true if the rows of the last step start a new sequence: the caller drops its sequence before decoding them
MTMD_API bool mtmd_audio_stream_is_seq_start(const mtmd_audio_stream * stream);

// audio rows whose text has been sampled (prefix rows included), step() updates it from last_token
MTMD_API int64_t mtmd_audio_stream_get_n_rows(const mtmd_audio_stream * stream);

// audio rows up to the end of the last flush
// once get_n_rows() reaches it, the text of the flushed audio has been sampled
MTMD_API int64_t mtmd_audio_stream_get_n_rows_flushed(const mtmd_audio_stream * stream);

/////////////////////////////////////////
// EXPERIMENTAL API for picture and video generation, subjected to breaking changes

enum mtmd_gen_image_noise {
    MTMD_GEN_IMAGE_NOISE_PHILOX, // the noise of torch on a CUDA card, the same on every system
    MTMD_GEN_IMAGE_NOISE_STD,    // the normal distribution of the C++ library
};

// a field that is not given takes the value of the model file, else a common one; the log line at the start names all values and where they come from
struct mtmd_gen_image_params {
    int32_t  width;      // in pixels, a multiple of mtmd_gen_image_size_multiple()
    int32_t  height;
    int32_t  n_frames;   // 1 for a picture; a video has 4 * n + 1 frames, one of LTX 8 * n + 1
    int32_t  n_batch;    // pictures or videos to make, each has the seed of the one before it + 1
    int32_t  n_steps;    // 0 = not given
    float    cfg_scale;  // classifier-free guidance scale, 1 = off; below 0 = not given
    uint32_t seed;       // UINT32_MAX for random
    enum mtmd_gen_image_noise noise;
    const char * sampler;    // see mtmd_gen_image_sampler_name(), for example "euler"; NULL = not given
    const char * schedule;   // see mtmd_gen_image_schedule_name(), for example "simple"; NULL = not given
    float        flow_shift; // of the noise levels, above 1 more steps work on the large structures; 0 = not given
    float        eta;        // share of new noise in each step, for the samplers that add noise; below 0 = not given
    float        strength;   // how far init_image is changed, from 0 to 1 = not a trace of it; below 0 = not given
    const float * sigmas;    // own noise levels, falling from at most 1, instead of n_steps, schedule and flow_shift; NULL = not given
    size_t        n_sigmas;

    // called before each step, false ends the picture; can be NULL
    bool (*step_callback)(int32_t step, int32_t n_steps, void * user_data);
    void * step_callback_user_data;
};

// the encoded prompt, see mtmd_helper_gen_image() for the encoding
struct mtmd_gen_image_input {
    const float * text;     // n_text rows of the text model: of its last layer before the output norm, for a video model the output of the encoder
    size_t        n_text;
    const float * text_neg; // the same for the negative prompt, read when cfg_scale is not 1
    size_t        n_text_neg;

    // of the size of the result: a picture to start from, for a video its first frame; can be NULL
    const mtmd_bitmap * init_image;
    // pictures to edit, both sides a multiple of 32
    const mtmd_bitmap * const * images;
    size_t                      n_images;
    // for the first n_slots rows of both texts: 0 = text, i = a row of the i-th picture (from 1); the rows behind them are text
    const int32_t * slots;
    size_t          n_slots;
    // a byte for each pixel of the result, 0 = it stays as in init_image, which the parts that are drawn anew fit to; NULL: all is drawn
    const unsigned char * mask;

    const mtmd_bitmap * end_image; // the last frame of a clip, of the size of the result, NULL for none. See mtmd_gen_video_takes_end
};

MTMD_API bool mtmd_support_gen_image(const mtmd_context * ctx);
// the model makes videos (and reads the prompt through an encoder-only text model)
MTMD_API bool mtmd_support_gen_video(const mtmd_context * ctx);
MTMD_API bool mtmd_gen_video_takes_first(const mtmd_context * ctx); // its clips can start from a picture
MTMD_API bool mtmd_gen_image_is_ideogram(const mtmd_context * ctx);
MTMD_API bool mtmd_gen_image_takes_refs(const mtmd_context * ctx); // its network reads given pictures beside the prompt: it changes them, or puts what they show together
MTMD_API bool mtmd_gen_video_takes_end(mtmd_context * ctx); // its clips can have a given last frame beside the first one

// a size that suits the model, a random seed, everything else is not given
MTMD_API struct mtmd_gen_image_params mtmd_gen_image_params_default(const mtmd_context * ctx);
// the guidance scale that will be used: not 1 = the negative prompt is read
MTMD_API float mtmd_gen_image_cfg_scale(const mtmd_context * ctx, const struct mtmd_gen_image_params * params);
// name of the i-th one, NULL behind the last one
MTMD_API const char * mtmd_gen_image_sampler_name(int32_t i);
MTMD_API const char * mtmd_gen_image_schedule_name(int32_t i);
MTMD_API int32_t mtmd_gen_image_size_multiple(const mtmd_context * ctx);

// scales a picture to about the area of width * height pixels, both sides become a multiple of 32; NULL when its sides differ too much
// exact: the result has exactly width * height pixels, what is too wide or too high is cut off
MTMD_API mtmd_bitmap * mtmd_gen_image_fit(const mtmd_bitmap * image, int32_t width, int32_t height, bool exact);

// rgba: receives n_batch * n_frames * width * height * 4 bytes
// returns 0 on success, 1 on invalid parameters, 2 when a graph fails, 3 when the callback ended it
MTMD_API int32_t mtmd_gen_image(mtmd_context * ctx, const struct mtmd_gen_image_params * params, const struct mtmd_gen_image_input * input, unsigned char * rgba);

// the sound that belongs to a clip of the last request, MiniMax H3 with its sound decoder's file: n_samples pairs of a left and a right value in [-1, 1], valid until the next request.
// nullptr: the clip has none
MTMD_API bool mtmd_support_gen_music(const mtmd_context * ctx); // the result is that sound alone, the frames of the parameters are its length
MTMD_API int32_t mtmd_gen_music_frames(int32_t seconds);
MTMD_API const float * mtmd_gen_image_sound(const mtmd_context * ctx, int32_t i_batch, size_t * n_samples, int32_t * sample_rate);

// optional, once at the start and before the text encoder is loaded: the one-time work for results of this size (kernels, memory pools, how fast each card is),
// which the first request would do else. The mmproj may be loaded with a vocabulary-only text model for it
MTMD_API void mtmd_gen_image_prepare(mtmd_context * ctx, const struct mtmd_gen_image_params * params);
// bytes of the weights that mtmd_gen_image_settle() would place on the card, after mtmd_gen_image_prepare()
MTMD_API size_t mtmd_gen_image_bytes(const mtmd_context * ctx);
// optional, once at the start and behind the text encoder: one step and the decoder run, and the weights of all stages keep their places on the cards beside the text encoder,
// so no request moves one. false: no room for all of them at once
MTMD_API bool mtmd_gen_image_settle(mtmd_context * ctx, const struct mtmd_gen_image_params * params);
// after mtmd_gen_image_settle() gave false: each stage ran beside the text encoder in its full size all the same, they take turns there and nothing else has to leave the card
MTMD_API bool mtmd_gen_image_takes_turns(const mtmd_context * ctx);
// > 0: the rows of the encoded prompt are the inputs of so many layers of the text model behind each other (FLUX.2: 3, Krea 2: 12), else its last hidden state
MTMD_API int32_t mtmd_gen_image_reads_layers(const mtmd_context * ctx);
MTMD_API int32_t mtmd_gen_video_frames(const mtmd_context * ctx, double seconds, double fps); // the next length that the model can make
MTMD_API double mtmd_gen_video_fps(const mtmd_context * ctx); // frames a second of its clips when nothing else was asked for
MTMD_API bool mtmd_gen_image_is_magi(const mtmd_context * ctx); // its prompt stands in a text of its own

// Stable Diffusion: the file of the picture model has its own text encoder, no text model is needed
MTMD_API bool mtmd_gen_image_has_text_encoder(const mtmd_context * ctx);
// the rows of a prompt for a picture of this size, mtmd_gen_image_n_embd() values each, valid until the next call with the same `negative`: what the picture keeps away from
// returns their number, 0 when it failed
MTMD_API size_t mtmd_gen_image_encode_text(mtmd_context * ctx, const char * prompt, bool negative, int32_t width, int32_t height, const float ** rows);

// width of the rows of the encoded prompt, 0 without a picture generation model
MTMD_API int32_t mtmd_gen_image_n_embd(const mtmd_context * ctx);

// how many times larger this model makes pictures and clips, 1: it is no upscaler
MTMD_API int32_t mtmd_gen_image_upscale_factor(const mtmd_context * ctx);
// for one that can do several: factor 2 or 4, 0: 2. change: how much it draws anew, 0 to 1, below 0: as the model was published. false: this model does not do that factor
MTMD_API bool mtmd_gen_image_upscale_how(mtmd_context * ctx, int32_t factor, float change);
// rgba: n_frames pictures of width * height * 4 bytes, out: the same frames with both sides so many times as long. 0: done
MTMD_API int32_t mtmd_gen_image_upscale(mtmd_context * ctx, int32_t width, int32_t height, int32_t n_frames, uint32_t seed, const unsigned char * rgba, unsigned char * out);

// what is made, as it looks after a step and before it is decoded. height > 0: n pictures, or frames spread over the clip, of width * height * 3 bytes. height 0: n places of an object, each
// x, y, z of a cube, up is y, and red, green, blue; width: how many places a side of the cube has. n 0: how this model's steps look is not known yet. false: good enough, what there is now is
// decoded and is the result
typedef bool (*mtmd_gen_live_callback)(int32_t step, int32_t n_steps, int32_t width, int32_t height, int32_t n, const unsigned char * data, void * user_data);
// for the requests from now on, NULL: none
// other programs want the card while nothing is made: the network leaves it, its next use sends the weights from RAM again
MTMD_API void mtmd_gen_rest(mtmd_context * ctx);
// the layers of the network and the bytes of all its weights, 0 = none
MTMD_API int mtmd_gen_layers(const mtmd_context * ctx, size_t * bytes);
MTMD_API void mtmd_gen_live(mtmd_context * ctx, mtmd_gen_live_callback callback, void * user_data);

// this model makes a 3D object from a picture
MTMD_API bool mtmd_support_gen_object(const mtmd_context * ctx);
MTMD_API const char * mtmd_gen_object_ending(const mtmd_context * ctx); // of the file that mtmd_gen_object writes: .glb, .spz with Gaussians, .png for a picture without its background
MTMD_API bool mtmd_gen_object_cuts_only(const mtmd_context * ctx); // it only removes the background of a picture: mtmd_gen_object_cut
// rgba: a picture of width * height * 4 bytes, out: the same with its background transparent, as the object is made of it. 0: done
MTMD_API int32_t mtmd_gen_object_cut(mtmd_context * ctx, int32_t width, int32_t height, const unsigned char * rgba, unsigned char * out);
// rgba: as above; without a background remover among the files the object in it stands on transparent or on one plain colour. path: the file to write. said: before each part of the work, false stops. 0: done
MTMD_API int32_t mtmd_gen_object(mtmd_context * ctx, int32_t width, int32_t height, const unsigned char * rgba, uint32_t seed, const char * path, bool (*said)(const char * part, void * user), void * user);

MTMD_API bool mtmd_gen_object_motion_only(const mtmd_context * ctx); // it makes a body that moves of a clip of a person: mtmd_gen_object_motion, no picture
// next: fills the next frame, 3 bytes a pixel, false = there is none. path: the .glb. As above
MTMD_API int32_t mtmd_gen_object_motion(mtmd_context * ctx, int32_t width, int32_t height, float fps, bool (*next)(unsigned char * rgb, void * user), const char * path, bool (*said)(const char * part, void * user), void * user);
MTMD_API bool mtmd_gen_object_told(const mtmd_context * ctx); // it makes a figure that moves as a sentence says: mtmd_gen_object_tell, no picture
// rows: what the text model makes of the sentence, of params its frames (30 a second), steps, guidance, seed and callback count. path: the .glb. 0: done
MTMD_API int32_t mtmd_gen_object_tell(mtmd_context * ctx, const struct mtmd_gen_image_params * params, const char * prompt, const float * rows, size_t n_rows, const char * path);
MTMD_API bool mtmd_gen_object_moves(const mtmd_context * ctx); // a mesh of any kind moves as a sentence says: mtmd_gen_object_move, no picture
// mesh and path: .glb files. prompt: as "walk", or "1walk 3stop" with the seconds of each. Of params the steps, guidance and seed count, 0 steps: as many as the model likes. 0: done
MTMD_API int32_t mtmd_gen_object_move(mtmd_context * ctx, const struct mtmd_gen_image_params * params, const char * prompt, const char * mesh, const char * path, bool (*said)(const char * part, void * user), void * user);
MTMD_API bool mtmd_gen_object_bones_only(const mtmd_context * ctx); // it gives a mesh bones: mtmd_gen_object_bones, no picture
// mesh and path: .glb files, the second gets what the first holds and bones. As above
MTMD_API int32_t mtmd_gen_object_bones(mtmd_context * ctx, const char * mesh, uint32_t seed, const char * path, bool (*said)(const char * part, void * user), void * user);

// test function: encodes a picture or a clip to its latent and decodes it again
MTMD_API int32_t mtmd_gen_image_roundtrip(mtmd_context * ctx, int32_t width, int32_t height, int32_t n_frames, const unsigned char * rgba, unsigned char * out);

/////////////////////////////////////////
// EXPERIMENTAL API for audio generation, subjected to breaking changes

// represent the pipeline type
enum mtmd_gen_audio_type {
    MTMD_GEN_AUDIO_TYPE_NONE, // not supported
    MTMD_GEN_AUDIO_TYPE_QWEN3TTS,
    MTMD_GEN_AUDIO_TYPE_POCKETTTS,
    MTMD_GEN_AUDIO_TYPE_SOPRANO,
    MTMD_GEN_AUDIO_TYPE_LFM3A,
    MTMD_GEN_AUDIO_TYPE_CHATTERBOX,
    MTMD_GEN_AUDIO_TYPE_DRAMA3,
    MTMD_GEN_AUDIO_TYPE_ZONOS3,
    MTMD_GEN_AUDIO_TYPE_YUE2,
    MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3,
    MTMD_GEN_AUDIO_TYPE_FISH_S2,
    MTMD_GEN_AUDIO_TYPE_MOSHI,
    MTMD_GEN_AUDIO_TYPE_KOKORO,
    MTMD_GEN_AUDIO_TYPE_TINY_VOCA,
    MTMD_GEN_AUDIO_TYPE_VOXCPM2,
    MTMD_GEN_AUDIO_TYPE_REVERB,
    MTMD_GEN_AUDIO_TYPE_BREEZE,
    MTMD_GEN_AUDIO_TYPE_HIGGS,
    MTMD_GEN_AUDIO_TYPE_MOSS,
    MTMD_GEN_AUDIO_TYPE_VOXTRAL,
};

struct mtmd_gen_audio_info {
    enum mtmd_gen_audio_type type;
    int32_t sample_rate; // in Hz, for example 24000 for qwen3tts
    int32_t n_channels;  // 1 = mono, 2 = stereo (mtmd_gen_out::audio is interleaved)
    const char * model_variant; // name of the weight variant, can be nullptr if not applicable
    int32_t n_voices; // predefined voices, see mtmd_gen_audio_voice_name()
    bool states_only; // the backbone gives no logits, the pipeline samples by itself: the caller passes LLAMA_TOKEN_NULL
};

MTMD_API struct mtmd_gen_audio_info mtmd_gen_audio_get_info(const mtmd_context * ctx);

// read a named tensor of the gen audio model as F32, returns the element count (0 if not found), out may be null to query the size
MTMD_API size_t mtmd_gen_audio_read_tensor(mtmd_context * ctx, const char * name, float * out, size_t n_max);
// name of the idx-th predefined voice, nullptr when idx is out of range; idx 0 is the default voice
MTMD_API const char * mtmd_gen_audio_voice_name(const mtmd_context * ctx, int32_t idx);

// pronunciation of a word by the letter-to-sound model of the mmproj, for the tts_g2p() of the "tts" chat template
// (see common_chat_get_tts_prompt()); the phonemes are separated by spaces, in the notation of the model (tiny-voca: CMUdict)
// returns the length written to buf (NUL terminated), 0 if the model has no letter-to-sound model or no pronunciation,
// -1 if buf is too small; does not run a graph, can be called from any thread
MTMD_API int32_t mtmd_gen_audio_g2p(const mtmd_context * ctx, const char * word, char * buf, size_t buf_size);

// predefined voice with this name as a voice bitmap, to pass as speaker reference
// returns nullptr if there is no such voice, the caller must free it
MTMD_API mtmd_bitmap * mtmd_gen_audio_get_voice(const mtmd_context * ctx, const char * name);


enum mtmd_gen_process_type {
    MTMD_GEN_PROCESS_TYPE_GEN_CODE, // h_state to semantic (codes, mel-spectrogram, etc.)
    MTMD_GEN_PROCESS_TYPE_GEN_WAV,  // convert semantic to PCM audio
                                    // for qwen3tts, this is code2wav
                                    // for pocket-tts, this is mimi decoder
                                    // for lfm3a, this is the codec decoder + ISTFT, n_codes == 0 flushes the tail
                                    // for yue2, this is one VAE pass, the caller splits a long song into tiles
                                    // for minimax_music3, this is one window: flow matching + vocoder
};

struct mtmd_gen_inp {
    enum mtmd_gen_process_type type;

    // for MTMD_GEN_PROCESS_TYPE_GEN_CODE
    int32_t code0;  // the sampled codebook 0 entry from backbone
    float * embd;   // the hidden state from backbone, must have n_text_embd elements
    int32_t top_k;
    float   top_p;
    float   temp; // sampling temperature, or noise scale for flow-matching decoders (0 = no noise)
    float   penalty_repeat; // repetition penalty of the sampled codes, <= 1 is off
    int32_t penalty_last_n; // frames the repetition penalty looks back on

    // for MTMD_GEN_PROCESS_TYPE_GEN_WAV
    // pass either codes (discrete) or feats (continuous), depending on the pipeline
    // lfm3a GEN_CODE also takes codes: the codes revealed so far, -1 for a masked codebook
    // moshi GEN_CODE: code0 is the sampled text token; with codes (all of the frame), only their backbone embedding is built
    // zonos3 GEN_WAV: -1 for a residual code not known yet, the frame is decoded without it
    // kokoro GEN_WAV takes both: codes are the phoneme tokens, feats is the voice row (256 values) then the backbone state of each token
    // reverb GEN_CODE: codes (8 per frame, 1024 = mask) -> backbone rows in out feats,
    //                  or feats (hidden states) -> head logits, 8 * 1025 per row
    // reverb GEN_WAV: at most 96 frames of codes per call, the caller tiles a long take
    int32_t * codes;
    size_t    n_codes;
    const float * feats;
    size_t        n_feats;
    float speed; // kokoro: speaking speed, > 0 (default: 1.0)

    // voxcpm2 GEN_CODE: embd is the hidden state of a backbone row and feats its input row (n_text_embd elements, null for a text row)
    //                   code0 >= 0 makes the next frame; code0 < 0 for prompt rows, the residual LM only reads them,
    //                   n_codes of them (1 if 0) in embd and feats, all text rows or all audio rows
    // yue2 GEN_CODE: n_codes is the frame count, codes is not read (the backbone state holds them)
    // backbone_state: llama_state_seq_get_data() of the backbone_n_past positions (prompt, codes, end token)
    const uint8_t * backbone_state;
    size_t          backbone_state_size;
    int32_t         backbone_n_past;

    // flow matching: steps of the ODE solver, <= 0 = model default (yue2 GEN_CODE: 32, minimax_music3 GEN_WAV: 30, voxcpm2 GEN_CODE: 10)
    int32_t n_steps;

    // breeze GEN_CODE: codes alone are the tokens of a text, their backbone rows come back in feats;
    //                  with feats (backbone states with, then without the instruction) codes are the first codes spoken so far
    // minimax_music3 GEN_CODE: feats holds the backbone hidden rows, cond then uncond with guidance
    // classifier-free guidance scale, <= 0 = model default (minimax_music3 residual codes: 1.5, voxcpm2 GEN_CODE: 2.0)
    float cfg_scale;
};

struct mtmd_gen_out {
    // note: output memory is owned by the state, valid until the next process() call with this state

    // for MTMD_GEN_PROCESS_TYPE_GEN_CODE
    const int32_t * codes;
    size_t          n_codes;
    const float * feats; // continuous counterpart of codes
    size_t        n_feats;
    const float * embd; // the generated hidden state, to be fed back to backbone
                        // it must have n_text_embd elements
    bool is_eos; // only set by pipelines having the EOS head inside mmproj

    // for MTMD_GEN_PROCESS_TYPE_GEN_WAV
    const float * audio;
    size_t        n_samples; // total over all channels
};

struct mtmd_gen_state_params {
    uint32_t seed; // UINT32_MAX for random
};

MTMD_API struct mtmd_gen_state_params mtmd_gen_state_params_default(void);

// returns nullptr if the model does not support audio generation
MTMD_API mtmd_gen_state * mtmd_gen_state_init(mtmd_context * ctx, struct mtmd_gen_state_params params);
MTMD_API void             mtmd_gen_state_free(mtmd_gen_state * state);

// clear the decoder state (cold start), keep the RNG stream
MTMD_API void             mtmd_gen_state_reset(mtmd_gen_state * state);

// copy the gen-side reference data of the last mtmd_encode_chunk() call into the state (speaker clip or predefined voice)
// returns non-zero if the last encode produced no such data
MTMD_API int32_t          mtmd_gen_state_set_ref(mtmd_context * ctx, mtmd_gen_state * state);

// codes of the reference held by the state (frame-major, e.g. drama3: 10 per frame), NULL if it has none
// valid until the next mtmd_gen_state_set_ref() / mtmd_gen_state_free() on this state
MTMD_API const int32_t *  mtmd_gen_state_get_ref_codes(const mtmd_gen_state * state, size_t * n_codes);

// defaults tuned for the loaded pipeline, callers override only what they care about
MTMD_API struct mtmd_gen_inp mtmd_gen_inp_default(const mtmd_context * ctx);

// run one step and update the state in place
// the caller drives the backbone and collects the audio frames
// thread-safe across gen states
MTMD_API int32_t mtmd_gen_audio_process(mtmd_context * ctx,
                                mtmd_gen_state * state,
                                const struct mtmd_gen_inp * inp,
                                struct mtmd_gen_out * out);

/////////////////////////////////////////

// test function, to be used in test-mtmd-c-api.c
MTMD_API mtmd_input_chunks * mtmd_test_create_input_chunks(void);

#ifdef __cplusplus
} // extern "C"
#endif

// Get memory usage of the current model in bytes, per backend device
// Note: this is an unstable API, used internally by fit_params; it WILL be removed or changed without deprecation
#ifdef __cplusplus
struct mtmd_memory_usage {
    std::map<ggml_backend_dev_t, size_t> backend_mem_usage;
    // for models that use non-causal attention, max_tokens must not exceed n_ubatch of llama_context
    int image_max_tokens;
    bool use_non_causal;
};
MTMD_API struct mtmd_memory_usage mtmd_get_memory_usage(
    const char * mmproj_fname,
    struct mtmd_context_params ctx_params);
#endif

//
// C++ wrappers
//

#ifdef __cplusplus

namespace mtmd {

struct mtmd_context_deleter {
    void operator()(mtmd_context * val) { mtmd_free(val); }
};
using context_ptr = std::unique_ptr<mtmd_context, mtmd_context_deleter>;

struct mtmd_bitmap_deleter {
    void operator()(mtmd_bitmap * val) { mtmd_bitmap_free(val); }
};
using bitmap_ptr = std::unique_ptr<mtmd_bitmap, mtmd_bitmap_deleter>;

struct mtmd_input_chunks_deleter {
    void operator()(mtmd_input_chunks * val) { mtmd_input_chunks_free(val); }
};
using input_chunks_ptr = std::unique_ptr<mtmd_input_chunks, mtmd_input_chunks_deleter>;

struct mtmd_input_chunk_deleter {
    void operator()(mtmd_input_chunk * val) { mtmd_input_chunk_free(val); }
};
using input_chunk_ptr = std::unique_ptr<mtmd_input_chunk, mtmd_input_chunk_deleter>;

struct mtmd_batch_deleter {
    void operator()(mtmd_batch * val) { mtmd_batch_free(val); }
};
using batch_ptr = std::unique_ptr<mtmd_batch, mtmd_batch_deleter>;

struct mtmd_audio_stream_deleter {
    void operator()(mtmd_audio_stream * val) { mtmd_audio_stream_free(val); }
};
using audio_stream_ptr = std::unique_ptr<mtmd_audio_stream, mtmd_audio_stream_deleter>;

struct mtmd_gen_state_deleter {
    void operator()(mtmd_gen_state * val) { mtmd_gen_state_free(val); }
};
using gen_state_ptr = std::unique_ptr<mtmd_gen_state, mtmd_gen_state_deleter>;

struct bitmap {
    bitmap_ptr ptr;
    bitmap() : ptr(nullptr) {}
    bitmap(mtmd_bitmap * bitmap) : ptr(bitmap) {}
    bitmap(bitmap && other) noexcept : ptr(std::move(other.ptr)) {}
    bitmap(uint32_t nx, uint32_t ny, const unsigned char * data) {
        ptr.reset(mtmd_bitmap_init(nx, ny, data));
    }
    ~bitmap() = default;
    uint32_t nx() const { return mtmd_bitmap_get_nx(ptr.get()); }
    uint32_t ny() const { return mtmd_bitmap_get_ny(ptr.get()); }
    const unsigned char * data() const { return mtmd_bitmap_get_data(ptr.get()); }
    size_t n_bytes() const { return mtmd_bitmap_get_n_bytes(ptr.get()); }
    std::string id() const { return mtmd_bitmap_get_id(ptr.get()); }
    void set_id(const char * id) const { mtmd_bitmap_set_id(ptr.get(), id); }
};

struct bitmaps {
    std::vector<bitmap> entries;
    ~bitmaps() = default;
    // return list of pointers to mtmd_bitmap
    // example:
    //   auto bitmaps_c_ptr = bitmaps.c_ptr();
    //   int32_t res = mtmd_tokenize(... bitmaps_c_ptr.data(), bitmaps_c_ptr.size());
    std::vector<const mtmd_bitmap *> c_ptr() {
        std::vector<const mtmd_bitmap *> res(entries.size());
        for (size_t i = 0; i < entries.size(); i++) {
            res[i] = entries[i].ptr.get();
        }
        return res;
    }
};

struct input_chunks {
    input_chunks_ptr ptr;
    input_chunks() = default;
    input_chunks(mtmd_input_chunks * chunks) : ptr(chunks) {}
    ~input_chunks() = default;
    size_t size() const { return mtmd_input_chunks_size(ptr.get()); }
    const mtmd_input_chunk * operator[](size_t idx) const {
        return mtmd_input_chunks_get(ptr.get(), idx);
    }
};

} // namespace mtmd

#endif

#endif
