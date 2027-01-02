#include "llama-fork.h"
#include "arg.h"
#include "common.h"
#include "download.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "speculative.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <sstream>
#include <unordered_set>

#undef NDEBUG
#include <cassert>

void common_models_split_fork(common_params & params); // common/arg.cpp

// -m with all files of a sound model; those of a picture model stay together
static void test_model_files() {
    auto write = [](const char * path, const char * arch, const char * has) {
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", arch);
        if (has) { gguf_set_val_bool(g.get(), has, true); }
        assert(gguf_write_to_file(g.get(), path, true));
    };
    const std::string text = "test-files-text.gguf", speak = "test-files-speak.gguf", hear = "test-files-hear.gguf", packed = "test-files-packed.gguf", net = "test-files-net.gguf", vae = "test-files-vae.safetensors";
    write(text.c_str(), "kokoro", nullptr);
    write(speak.c_str(), "clip", "clip.has_gen_audio_encoder");
    write(hear.c_str(), "clip", "clip.has_audio_encoder");
    write(packed.c_str(), "clip", "clip.has_gen_image_encoder");
    write(net.c_str(), "flux", nullptr);
    std::ofstream(vae) << "no gguf";
    auto split = [](const std::string & m, const std::string & mmproj = "") {
        common_params p;
        p.model.path = m; p.mmproj.path = mmproj;
        common_models_split_fork(p);
        return p.model.path + "|" + p.mmproj.path;
    };
    assert(split(text + "," + speak) == text + "|" + speak);
    assert(split(hear + "," + text) == text + "|" + hear);
    assert(split(text) == text + "|");
    for (const auto & list : { net + "," + text + "," + vae, text + "," + packed, net + "," + text, text + "," + speak + "," + hear }) {
        assert(split(list) == list + "|");
    }
    // speech whose other networks are in the file of the backbone, with a codec beside it or not
    const std::string breeze = "test-files-breeze.gguf", codec = "test-files-codec.gguf", higgs = "test-files-higgs.gguf";
    write(breeze.c_str(), "breeze-tts-2", nullptr);
    write(codec.c_str(), "qwen3tts_tokenizer", nullptr);
    write(higgs.c_str(), "higgs-tts", nullptr);
    assert(split(breeze + "," + codec) == breeze + "|" + breeze + "," + codec);
    assert(split(codec + "," + breeze) == breeze + "|" + codec + "," + breeze);
    assert(split(higgs) == higgs + "|" + higgs);
    write(higgs.c_str(), "voxtral_tts", nullptr);
    assert(split(higgs) == higgs + "|" + higgs);
    assert(split(higgs + "," + higgs) == higgs + "|" + higgs);
    write(higgs.c_str(), "omnivoice-lm", nullptr); // its codes are in the file of the backbone, its codec is not
    write(codec.c_str(), "omnivoice-tokenizer", nullptr);
    assert(split(codec + "," + higgs) == higgs + "|" + codec + "," + higgs);
    const std::string moss = "test-files-moss.gguf"; // its backbone is a text model
    write(moss.c_str(), "moss_tts_delay", nullptr);
    assert(split(text + "," + moss) == text + "|" + text + "," + moss);
    assert(split(moss + "," + text) == text + "|" + moss + "," + text);
    for (const auto & f : { breeze, codec, higgs, moss }) { std::filesystem::remove(f); }
    {   // a model downloaded with its draft: the start finds the draft beside the model, it is no second model
        const std::string big = "test-files-big.gguf", draft = "test-files-draft.gguf";
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "llama");
        std::vector<std::string> words(1000, "a word of the vocabulary");
        std::vector<const char *> at;
        for (const auto & w : words) { at.push_back(w.c_str()); }
        gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", at.data(), at.size());
        assert(gguf_write_to_file(g.get(), big.c_str(), true));
        gguf_context_ptr d(gguf_init_empty());
        gguf_set_val_str(d.get(), "general.architecture", "dflash");
        gguf_set_val_u32(d.get(), "dflash.vocab_size", 1000);
        assert(gguf_write_to_file(d.get(), draft.c_str(), true));
        assert(split(big + "," + hear + "," + draft) == big + "|" + hear);
        assert(split(draft + "," + big + "," + hear) == big + "|" + hear);
        assert(split(big + "," + draft) == big + "|");
        for (const auto & f : { big, draft }) { std::filesystem::remove(f); }
    }
    assert(split(text + "," + speak, hear) == text + "," + speak + "|" + hear);   // given by hand: as it is
    bool refused = false;
    try { split(text + ",test-files-missing.gguf"); } catch (const std::invalid_argument & e) { refused = std::string(e.what()).find("missing") != std::string::npos; }
    assert(refused);
    for (const auto & f : { text, speak, hear, packed, net, vae }) { std::filesystem::remove(f); }
}

static void test_config_and_data_dirs() {
    namespace fs = std::filesystem;

    struct env_guard {
        std::string name;
        std::string prev;
        env_guard(const std::string & n) : name(n), prev(common_get_env(n)) {}
        ~env_guard() { common_set_env(name, prev); }
    };

    std::random_device rd;
    const fs::path root = fs::temp_directory_path() / ("llama-test-dirs-" + std::to_string(rd()));
    fs::create_directories(root);
    struct dir_guard {
        fs::path path;
        ~dir_guard() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};

    env_guard g_xdg("XDG_CONFIG_HOME");
    env_guard g_appdata("APPDATA");
    env_guard g_llama_home("LLAMA_HOME");

    const fs::path cfg_root = root / "cfg";
    common_set_env("XDG_CONFIG_HOME", cfg_root.string());
    common_set_env("APPDATA",         cfg_root.string());

    // getters are pure and do not create directories or move files
    const fs::path legacy_dir = fs_get_legacy_config_directory();
    const fs::path new_dir    = fs_get_config_directory();
    assert(legacy_dir == cfg_root / "llama.cpp");
    assert(new_dir    == cfg_root / "llama");
    assert(!fs::exists(new_dir));

    // LLAMA_HOME overrides the data directory
    const fs::path custom_home = root / "custom-home";
    common_set_env("LLAMA_HOME", custom_home.string());
    assert(fs_get_data_directory() == custom_home);
    common_set_env("LLAMA_HOME", "");

    auto parse_only_config = []() {
        common_params p;
        std::vector<std::string> argv_s = {"binary_name", "-m", "model_file.gguf"};
        std::vector<char *> argv;
        for (auto & s : argv_s) {
            argv.push_back(s.data());
        }
        assert(common_params_parse((int) argv.size(), argv.data(), p, LLAMA_EXAMPLE_COMMON));
        return p;
    };

    // legacy config.ini is moved to the new directory on first parse and applied
    fs::create_directories(legacy_dir);
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 77\n";
    }
    assert(fs_get_config_directory() == new_dir);
    assert(fs::exists(legacy_dir / "config.ini")); // getter alone did not move it
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(!fs::exists(legacy_dir / "config.ini"));
        assert(fs::exists(new_dir / "config.ini"));
    }

    // when both exist, the new config.ini is kept and wins
    {
        std::ofstream f(legacy_dir / "config.ini");
        f << "threads = 55\n";
    }
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 77);
        assert(fs::exists(legacy_dir / "config.ini"));
    }

#if !defined(_WIN32)
    // a dangling symlink at the destination is not overwritten, and legacy is still read
    fs::remove(new_dir / "config.ini");
    fs::create_symlink(root / "does-not-exist.ini", new_dir / "config.ini");
    {
        common_params p = parse_only_config();
        assert(p.cpuparams.n_threads == 55);
        assert(fs::is_symlink(fs::symlink_status(new_dir / "config.ini")));
        assert(fs::exists(legacy_dir / "config.ini"));
    }
#endif
}

static void test(void) {
    test_config_and_data_dirs();

    common_params params;

    auto assert_output_limits = [](int32_t n_batch, int32_t n_parallel, int32_t n_draft,
                                   int32_t total, int32_t per_seq) {
        const auto limits = common_speculative_get_output_limits(n_batch, n_parallel, n_draft);
        assert(limits.total == total);
        assert(limits.per_seq == per_seq);
    };

    assert_output_limits(16, 2,  3, 8, 4);
    assert_output_limits(16, 2, -1, 2, 1);
    assert_output_limits( 6, 2,  3, 6, 4);
    assert_output_limits( 2, 1,  3, 2, 2);
    assert_output_limits(
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max(),
            std::numeric_limits<int32_t>::max());

    {
        common_params_speculative spec;
        spec.synth_len = 3.4;

        auto assert_invalid = [](const common_params_speculative & value, int32_t n_max) {
            try {
                common_speculative_synth_rates_resolve(&value, n_max);
                assert(false);
            } catch (const std::invalid_argument &) {
            }
        };

        const auto rates = common_speculative_synth_rates_resolve(&spec, 4);
        assert(rates.size() == 4);
        assert(std::abs(rates[0] - 0.80581) < 1e-5);
        assert(std::abs(rates[1] - 0.64933) < 1e-5);
        assert(std::abs(rates[2] - 0.52323) < 1e-5);
        assert(std::abs(rates[3] - 0.42163) < 1e-5);
        assert(std::abs(1.0 + rates[0] + rates[1] + rates[2] + rates[3] - 3.4) < 1e-8);

        spec.synth_len = 1.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({0.0, 0.0, 0.0, 0.0}));

        spec.synth_len = 5.0;
        assert(common_speculative_synth_rates_resolve(&spec, 4) == std::vector<double>({1.0, 1.0, 1.0, 1.0}));

        spec.synth_len = 5.1;
        assert_invalid(spec, 4);

        spec.synth_len = std::numeric_limits<double>::quiet_NaN();
        assert_invalid(spec, 4);

        spec.synth_len = 0.0;
        assert_invalid(spec, 4);

        spec.synth_len = -1.0;
        spec.synth_rates = {0.8, 0.6, 0.4};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        assert(common_speculative_synth_rates_resolve(&spec, 4) == spec.synth_rates);

        spec.synth_rates = {0.8, 0.9, 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, std::numeric_limits<double>::quiet_NaN(), 0.4, 0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, -0.2};
        assert_invalid(spec, 4);

        spec.synth_rates = {0.8, 0.6, 0.4, 0.2};
        spec.synth_len = 3.0;
        assert_invalid(spec, 4);
    }

    {
        common_params base;
        base.n_parallel = 4;
        base.n_outputs_max_per_seq = 8;
        base.n_ubatch = 512;

        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_outputs_max == 4);
            assert(draft.n_outputs_max_per_seq == 1);
            assert(draft.n_ubatch == 512); // inherits the target by default
        }

        base.speculative.draft.n_ubatch = 8;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(draft.n_ubatch == 8);
        }

        base.moe_cache_fit = true;
        {
            const auto draft = common_base_params_to_speculative(base);
            assert(!draft.moe_cache_fit); // the MoE cache is only used by the target context
        }
    }

    printf("test-arg-parser: make sure there is no duplicated arguments in any examples\n\n");
    for (int ex = 0; ex < LLAMA_EXAMPLE_COUNT; ex++) {
        try {
            auto ctx_arg = common_params_parser_init(params, (enum llama_example)ex);
            common_params_add_preset_options(ctx_arg.options);
            std::unordered_set<std::string> seen_args;
            std::unordered_set<std::string> seen_env_vars;
            for (const auto & opt : ctx_arg.options) {
                // check for args duplications
                for (const auto & arg : opt.get_args()) {
                    if (seen_args.find(arg) == seen_args.end()) {
                        seen_args.insert(arg);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same argument: %s", arg.c_str());
                        exit(1);
                    }
                }
                // check for env var duplications
                for (const auto & env : opt.get_env()) {
                    if (seen_env_vars.find(env) == seen_env_vars.end()) {
                        seen_env_vars.insert(env);
                    } else {
                        fprintf(stderr, "test-arg-parser: found different handlers for the same env var: %s", env.c_str());
                        exit(1);
                    }
                }

                // exclude spec args from this check
                // ref: https://github.com/ggml-org/llama.cpp/pull/22397
                const bool skip = opt.is_spec;

                // ensure shorter argument precedes longer argument
                if (!skip && opt.args.size() > 1) {
                    const std::string first(opt.args.front());
                    const std::string last(opt.args.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }

                // same check for negated arguments
                if (opt.args_neg.size() > 1) {
                    const std::string first(opt.args_neg.front());
                    const std::string last(opt.args_neg.back());

                    if (first.length() > last.length()) {
                        fprintf(stderr, "test-arg-parser: shorter negated argument should come before longer one: %s, %s\n",
                                first.c_str(), last.c_str());
                        assert(false);
                    }
                }
            }
        } catch (std::exception & e) {
            printf("%s\n", e.what());
            assert(false);
        }
    }

    auto list_str_to_char = [](std::vector<std::string> & argv) -> std::vector<char *> {
        std::vector<char *> res;
        for (auto & arg : argv) {
            res.push_back(const_cast<char *>(arg.data()));
        }
        return res;
    };

    std::vector<std::string> argv;

    for (const auto ex : { LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_COMPLETION }) { // the same question gives the same answer, -1 draws a seed
        common_params of;
        argv = {"binary_name", "-m", "model_file.gguf"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), of, ex) && of.sampling.seed == 0);
        argv = {"binary_name", "-m", "model_file.gguf", "--seed", "-1"};
        assert(common_params_parse(argv.size(), list_str_to_char(argv).data(), of, ex) && of.sampling.seed == LLAMA_DEFAULT_SEED);
    }

    printf("test-arg-parser: test invalid usage\n\n");

    // missing value
    argv = {"binary_name", "-m"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (int)
    argv = {"binary_name", "-ngl", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // wrong value (enum)
    argv = {"binary_name", "-sm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    {
        common_params penalty_params;
        assert(penalty_params.sampling.penalty_last_n == 64);
        assert(penalty_params.sampling.dry_penalty_last_n == 64);

        argv = {"binary_name", "--repeat-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--dry-penalty-last-n", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "0"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-1"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "nan"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "--repeat-penalty", "-inf"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));

        const char * penalty_options[] = {"--frequency-penalty", "--presence-penalty"};
        const char * nonfinite_values[] = {"nan", "inf", "-inf"};
        for (const char * option : penalty_options) {
            for (const char * value : nonfinite_values) {
                argv = {"binary_name", option, value};
                assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), penalty_params, LLAMA_EXAMPLE_COMMON));
            }
        }
    }

    // non-existence arg in specific example (--draft cannot be used outside llama-speculative)
    argv = {"binary_name", "--draft", "123"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_EMBEDDING));

    argv = {"binary_name", "-lm", "hello"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // --ignore-eos is not supported with a grammar
    {
        common_params grammar_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\""};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_params, LLAMA_EXAMPLE_COMMON));

        common_params grammar_eos_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--grammar", "root ::= \"ok\"", "--ignore-eos"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), grammar_eos_params, LLAMA_EXAMPLE_COMMON));
    }

    printf("test-arg-parser: test valid usage\n\n");

    argv = {"binary_name", "-m", "model_file.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "model_file.gguf");

    {
        auto parse_shards = [&list_str_to_char](std::vector<std::string> args) {
            common_params shard_params;
            args.insert(args.begin(), {"binary_name", "-m", "model_file.gguf"});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), shard_params, LLAMA_EXAMPLE_COMMON));
            auto paths = shard_params.model.get_paths();
            assert(paths.front() == "model_file.gguf");
            return std::vector<std::string>(paths.begin() + 1, paths.end());
        };
        assert(parse_shards({"--shard", "a.gguf"}) == std::vector<std::string>({"a.gguf"}));
        const std::vector<std::string> two = {"a.gguf", "b.gguf"};
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf"}) == two);
        assert(parse_shards({"--shard", "a.gguf,b.gguf"}) == two);
        const std::vector<std::string> three = {"a.gguf", "b.gguf", "c.gguf"};
        assert(parse_shards({"--shard", "a.gguf,b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--shard", "a.gguf", "--shard", "b.gguf", "--shard", "c.gguf"}) == three);
        assert(parse_shards({"--ple", "p.gguf"}) == parse_shards({"--shard", "p.gguf"}));
        assert(parse_shards({"--shard", "model_file.gguf,a.gguf,b.gguf,a.gguf"}) == two);
    }

    argv = {"binary_name", "-t", "1234"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.cpuparams.n_threads == 1234);

    argv = {"binary_name", "--verbose"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.verbosity > 1);

    argv = {"binary_name", "-m", "abc.gguf", "--predict", "6789", "--batch-size", "9090"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "abc.gguf");
    assert(params.n_predict == 6789);
    assert(params.n_batch == 9090);

    // --draft cannot be used outside llama-speculative
    argv = {"binary_name", "--spec-draft-n-max", "123"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SPECULATIVE));
    assert(params.speculative.draft.n_max == 123);

    {
        // A metadata-only sidecar exercises auto-detection without downloading weights.
        const std::string path = "test-arg-parser-dfly.gguf";
        auto * gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.architecture", "hy_v4_next_dfly");
        assert(gguf_write_to_file(gguf, path.c_str(), true));
        gguf_free(gguf);

        auto parse_dfly = [&](std::vector<std::string> args, int32_t n_parallel = -1) {
            common_params dfly;
            args.insert(args.begin(), {"binary_name", "-md", path});
            assert(common_params_parse(args.size(), list_str_to_char(args).data(), dfly, LLAMA_EXAMPLE_SERVER));
            common_models_handler handler{};
            common_models_handler_apply(handler, dfly);
            assert(dfly.n_parallel == n_parallel);
            assert(dfly.speculative.types.back() == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY);
            assert(common_speculative_type_to_str(dfly.speculative.types.back()) == "draft-dfly");
            return common_speculative_n_max(&dfly.speculative);
        };

        assert(parse_dfly({}) == 5);
        assert(parse_dfly({"--spec-type", "draft-dfly", "--spec-draft-n-max", "3"}) == 3);
        assert_output_limits(512, 4, parse_dfly({"-np", "4", "--spec-draft-n-max", "7"}, 4), 32, 8);
        try {
            parse_dfly({"--spec-draft-n-max", "6", "--spec-draft-n-min", "7"});
            assert(false);
        } catch (const std::invalid_argument &) {
        }
        std::filesystem::remove(path);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_len == 3.4);
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-rates", "0.8,0.6,0.2"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
        assert(synth_params.speculative.synth_rates == std::vector<double>({0.8, 0.6, 0.2}));
    }

    {
        common_params synth_params;
        argv = {"binary_name", "--spec-synth-len", "3.4x"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), synth_params, LLAMA_EXAMPLE_SERVER));
    }

    argv = {"binary_name", "-lm", "none"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);

    argv = {"binary_name", "-lm", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    argv = {"binary_name", "-lm", "mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    argv = {"binary_name", "-lm", "mmap+mlock"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // the options of upstream's expert cache are accepted and set nothing (they would only waste VRAM); given arguments are still marked
    {
        common_params fit_params;
        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-fit", "-t", "4", "-ub", "256"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), fit_params, LLAMA_EXAMPLE_COMMON));
        assert(!fit_params.moe_cache_fit);
        assert(fit_params.moe_cache_fit_keep.threads && fit_params.moe_cache_fit_keep.n_ubatch);
        assert(!fit_params.moe_cache_fit_keep.threads_batch && !fit_params.moe_cache_fit_keep.load_mode && !fit_params.moe_cache_fit_keep.cpu_share);
        assert(!fit_params.moe_cache_fit_keep.n_batch);

        common_params lm_params;
        argv = {"binary_name", "-m", "model_file.gguf", "-tb", "4", "-lm", "dio", "--moe-cache-cpu-share", "0.5", "--moe-cache-mib", "4096", "-b", "1024"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
        assert(!lm_params.moe_cache_fit && lm_params.moe_cache_size == 0 && lm_params.moe_cache_cpu_share == 0.0f);
        assert(lm_params.moe_cache_fit_keep.threads_batch && lm_params.moe_cache_fit_keep.load_mode && !lm_params.moe_cache_fit_keep.cpu_share);
        assert(lm_params.moe_cache_fit_keep.n_batch);
        assert(!lm_params.moe_cache_fit_keep.threads && !lm_params.moe_cache_fit_keep.n_ubatch);

        argv = {"binary_name", "-m", "model_file.gguf", "--moe-cache-cpu-share", "1.5"};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), lm_params, LLAMA_EXAMPLE_COMMON));
    }

    // multi-value args (CSV)
    argv = {"binary_name", "--lora", "file1.gguf,\"file2,2.gguf\",\"file3\"\"3\"\".gguf\",file4\".gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.lora_adapters.size() == 4);
    assert(params.lora_adapters[0].path == "file1.gguf");
    assert(params.lora_adapters[1].path == "file2,2.gguf");
    assert(params.lora_adapters[2].path == "file3\"3\".gguf");
    assert(params.lora_adapters[3].path == "file4\".gguf");

    {
        std::string ts_exact;
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            ts_exact += (i > 0 ? "," : "") + std::to_string(i + 1);
        }
        common_params p_ts;
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_ts.tensor_split[i] == static_cast<float>(i + 1));
        }

        common_params p_fitt;
        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_exact};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
        for (size_t i = 0; i < llama_max_devices(); ++i) {
            assert(p_fitt.fit_params_target[i] == static_cast<size_t>(i + 1) * 1024 * 1024);
        }

        std::string ts_too_many = ts_exact + ",99";
        argv = {"binary_name", "-m", "model.gguf", "-ts", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_ts, LLAMA_EXAMPLE_COMMON));

        argv = {"binary_name", "-m", "model.gguf", "-fitt", ts_too_many};
        assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), p_fitt, LLAMA_EXAMPLE_COMMON));
    }

// skip this part on windows, because setenv is not supported
#ifdef _WIN32
    printf("test-arg-parser: skip on windows build\n");
#else
    printf("test-arg-parser: test environment variables (valid + invalid usages)\n\n");

    // the two networks of a model and their LoRAs, in any order with -m
    argv = {"binary_name", "-mh", "h.st", "-m", "vae.st", "-ml", "l.st", "-lorah", "C:\\x\\a.st:0.5,b.st", "-loral", "c.st"};
    params = common_params();
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(params.model.path == "vae.st,h.st,l.st" && params.lora_adapters.size() == 3 && params.lora_adapters[0].path == "C:\\x\\a.st" && params.lora_adapters[0].scale == 0.5f && params.lora_adapters[1].scale == 1.0f);

    {   // the text encoder that the same process reads next has a -m of its own
        common_params encoder;
        argv = {"binary_name", "-m", "umt5.gguf"};
        assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), encoder, LLAMA_EXAMPLE_MTMD));
        assert(encoder.model.path == "umt5.gguf");
    }
    for (const char * key : { "model-high", "model-low", "lora-high", "lora-low" }) { llama_moe_set_opt(key, ""); } // they are of the whole process

    setenv("LLAMA_API_KEY", "secret", true);
    argv = {"binary_name"};
    params = common_params();
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(params.api_keys == std::vector<std::string>{ "secret" });
    argv = {"binary_name", "--api-key", "other", "-noapikey"};
    params = common_params();
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_SERVER));
    assert(params.api_keys.empty() && !getenv("LLAMA_API_KEY"));

    setenv("LLAMA_ARG_THREADS", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "blah.gguf");
    assert(params.cpuparams.n_threads == 1010);

    setenv("LLAMA_ARG_LOAD_MODE", "blah", true);
    argv = {"binary_name"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    setenv("LLAMA_ARG_LOAD_MODE", "mmap", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);

    setenv("LLAMA_ARG_LOAD_MODE", "mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "mmap+mlock", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);

    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    printf("test-arg-parser: test negated environment variables\n\n");

    setenv("LLAMA_ARG_LOAD_MODE", "none", true);
    setenv("LLAMA_ARG_NO_PERF", "1", true); // legacy format
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_NONE);
    assert(params.no_perf == true);

    printf("test-arg-parser: test environment variables being overwritten\n\n");

    setenv("LLAMA_ARG_MODEL", "blah.gguf", true);
    setenv("LLAMA_ARG_THREADS", "1010", true);
    argv = {"binary_name", "-m", "overwritten.gguf"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.model.path == "overwritten.gguf");
    assert(params.cpuparams.n_threads == 1010);
#endif // _WIN32

    printf("test-arg-parser: test download functions\n\n");
    const char * GOOD_URL = "http://ggml.ai/";
    const char * BAD_URL  = "http://ggml.ai/404";

    {
        printf("test-arg-parser: test good URL\n\n");
        auto res = common_remote_get_content(GOOD_URL, {});
        assert(res.first == 200);
        assert(res.second.size() > 0);
        std::string str(res.second.data(), res.second.size());
        assert(str.find("llama.cpp") != std::string::npos);
    }

    {
        printf("test-arg-parser: test bad URL\n\n");
        auto res = common_remote_get_content(BAD_URL, {});
        assert(res.first == 404);
    }

    {
        printf("test-arg-parser: test max size error\n");
        common_remote_params params;
        params.max_size = 1;
        try {
            common_remote_get_content(GOOD_URL, params);
            assert(false && "it should throw an error");
        } catch (std::exception & e) {
            printf("  expected error: %s\n\n", e.what());
        }
    }

    printf("test-arg-parser: all tests OK\n\n");
}

int main(void) {
    try {
        test_model_files();
        test();
    } catch (std::exception & e) {
        fprintf(stderr, "test-arg-parser: exception: %s\n", e.what());
        return 1;
    }
    return 0;
}
