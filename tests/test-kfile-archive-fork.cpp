// fork: a release's solid kernel archives (ggml-cuda/kfile-archive-fork.h): the card's folder comes out whole, the sister's stays in, a cut or damaged archive leaves nothing
#include "../ggml/src/ggml-cuda/kfile-archive-fork.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

extern "C" {   // vendor/zstd, compiled into kfile-archive-fork.cpp
void * ZSTD_createCCtx(void);
size_t ZSTD_freeCCtx(void * c);
size_t ZSTD_CCtx_setParameter(void * c, int param, int value);
size_t ZSTD_compress2(void * c, void * dst, size_t dst_cap, const void * src, size_t src_size);
size_t ZSTD_decompress(void * dst, size_t dst_cap, const void * src, size_t src_size);
}

static int fails = 0;
static void check(bool ok, const std::string & what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    fails += !ok;
}

static std::string tar_member(const std::string & name, const std::string & data) {
    char h[512] = {};
    snprintf(h, 100, "%s", name.c_str());
    snprintf(h + 124, 12, "%011llo", (unsigned long long) data.size());
    h[156] = '0';
    return std::string(h, 512) + data + std::string((512 - data.size() % 512) % 512, '\0');
}

static void write(const std::filesystem::path & p, const std::string & s) { std::ofstream(p, std::ios::binary).write(s.data(), (std::streamsize) s.size()); }

static std::string zst(const std::string & s) {
    std::string  o(s.size() + s.size() / 8 + 1024, '\0');
    void *       c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, 201, 1);   // ZSTD_c_checksumFlag, as the zstd program sets it
    const size_t n = ZSTD_compress2(c, &o[0], o.size(), s.data(), s.size());
    ZSTD_freeCCtx(c);
    o.resize(n);
    return o;
}

static std::map<std::string, std::string> read_dir(const std::filesystem::path & d) {
    std::map<std::string, std::string> r;
    std::error_code ec;
    for (const auto & e : std::filesystem::directory_iterator(d, ec)) {
        std::ifstream f(e.path(), std::ios::binary);
        r[e.path().filename().string()] = std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    return r;
}

template <typename T> static void put(std::string & s, size_t at, T v) { memcpy(&s[at], &v, sizeof(v)); }
template <typename T> static T    get(const std::string & s, size_t at) { T v; memcpy(&v, s.data() + at, sizeof(v)); return v; }

// NVIDIA's file of one ELF stored as it is; hs: its image header is 64 bytes, 112 or 120 for the newest cards
static std::string fatbin(const std::string & elf, uint32_t hs, uint64_t flags) {
    std::string s(16 + hs, '\0');
    put<uint32_t>(s, 0, 0xBA55ED50u); put<uint16_t>(s, 4, 1); put<uint16_t>(s, 6, 16); put<uint64_t>(s, 8, hs + elf.size());
    put<uint16_t>(s, 16, 2); put<uint16_t>(s, 18, 0x101); put<uint32_t>(s, 20, hs); put<uint64_t>(s, 24, elf.size()); put<uint32_t>(s, 44, 86); put<uint64_t>(s, 56, flags);
    if (hs > 64) { s[16 + hs - 1] = 'o'; }   // what follows the 64 bytes stays
    return s + elf;
}

int main() {
    std::string elf = "\x7f" "ELF";
    for (int i = 0; i < 40000; ++i) { elf += (char) (i % 97 + i / 5000); }
    elf.resize(elf.size() / 8 * 8);
    for (uint32_t hs : { 64u, 112u, 120u }) {
        const std::string f = fatbin(elf, hs, 0x11);
        const auto        v = ggml_kf_fatbin_pack(std::vector<char>(f.begin(), f.end()));
        const std::string p(v.begin(), v.end());
        const uint64_t    size = get<uint64_t>(p, 24), n = get<uint32_t>(p, 32);
        std::string       back(elf.size(), '\0');
        const size_t      m = p.size() == 16 + hs + size ? ZSTD_decompress(&back[0], back.size(), p.data() + 16 + hs, n) : 0;
        check(p.size() < f.size() / 4 && get<uint64_t>(p, 8) == p.size() - 16 && size % 8 == 0 && size - n < 8 && get<uint64_t>(p, 56) == 0x8011 && get<uint64_t>(p, 72) == elf.size() &&
              m == elf.size() && back == elf && p.compare(16, 8, f, 16, 8) == 0 && p[16 + hs - 1] == f[16 + hs - 1], "kernel file packed again, image header of " + std::to_string(hs) + " bytes");
        check(ggml_kf_fatbin_pack(v) == v, "a packed kernel file stays as it is");
    }
    const std::string junk(5000, 'x');
    check(ggml_kf_fatbin_pack(std::vector<char>(junk.begin(), junk.end())).size() == junk.size(), "another file stays as it is");

    const std::filesystem::path d = std::filesystem::temp_directory_path() / ("kfile-archive-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(d);
    std::map<std::string, std::string> want;
    std::string tar = tar_member("nv/sm86/rev", "abc-1\n") + tar_member("nv/sm89/rev", "abc-1\n");
    want["rev"] = "abc-1\n";
    for (int i = 0; i < 40; ++i) {   // more files than the writer's 16 threads
        const std::string n = "f" + std::to_string(i) + ".fatbin", c(1000 + 3777 * i, (char) ('a' + i % 26));
        tar += tar_member("nv/sm86/" + n, c) + tar_member("nv/sm89/" + n, "the other card's " + n);
        want[n] = c;
    }
    tar += tar_member("nv/sm86/../../evil", "x") + tar_member("nv/sm86/sub/x", "x") + tar_member("nv/sm86/.hidden", "x") + tar_member("nv/sm867/x", "x");
    const std::string b0 = zst(tar_member("nv/sm75/rev", "abc-1\n") + tar_member("nv/sm75/a.fatbin", "turing")), b1 = zst(tar), b2 = zst(tar_member("amd/gfx1200/rev", "abc-1\n") + std::string(1024, '\0'));
    const std::string table = std::to_string(b0.size()) + " nv/sm75\n" + std::to_string(b1.size()) + " nv/sm86 nv/sm89\n" + std::to_string(b2.size()) + " amd/gfx1200\n";
    std::string front(8, '\0');
    put<uint32_t>(front, 0, 0x184D2A50u); put<uint32_t>(front, 4, (uint32_t) table.size());
    const std::string whole = front + table + b0 + b1 + b2;
    const std::filesystem::path z = d / "kernels.zst";
    write(z, whole);
    const auto where = ggml_kf_archive_folders(z);
    const uint64_t at0 = 8 + table.size();
    check(where.size() == 4 && where.at("nv/sm75").offset == at0 && where.at("nv/sm86").offset == at0 + b0.size() && where.at("nv/sm89").offset == at0 + b0.size() &&
          where.at("nv/sm86").size == b1.size() && where.at("amd/gfx1200").offset == at0 + b0.size() + b1.size(), "the table of contents: 4 folders in 3 blocks");
    std::string err = ggml_kf_archive_unpack(z, where.at("nv/sm86"), "nv/sm86", d / "out");
    check(err.empty() && read_dir(d / "out") == want, "the card's 41 files, nothing of the sister card, nothing outside the folder " + err);
    check(!std::filesystem::exists(d / "evil") && !std::filesystem::exists(d.parent_path() / "evil"), "a name with .. is passed over");
    err = ggml_kf_archive_unpack(z, where.at("nv/sm75"), "nv/sm75", d / "first") + ggml_kf_archive_unpack(z, where.at("amd/gfx1200"), "amd/gfx1200", d / "last");
    check(err.empty() && read_dir(d / "first").size() == 2 && read_dir(d / "last").size() == 1, "the first and the last block " + err);

    err = ggml_kf_archive_unpack(z, where.at("nv/sm86"), "nv/sm120a", d / "none");
    check(!err.empty() && !std::filesystem::exists(d / "none"), "a folder the block does not hold: " + err);
    write(d / "cut.zst", whole.substr(0, at0 + b0.size() + b1.size() / 2));
    err = ggml_kf_archive_unpack(d / "cut.zst", where.at("nv/sm86"), "nv/sm86", d / "cut");
    check(!err.empty() && !std::filesystem::exists(d / "cut"), "a file cut in the block: " + err);
    int wrong = 0, seen = 0;
    for (size_t at = at0 + b0.size(); at < at0 + b0.size() + b1.size(); at += b1.size() / 60) {   // one changed byte anywhere in the block
        std::string bad = whole;
        bad[at] ^= 0x55;
        write(d / "bad.zst", bad);
        const std::string e = ggml_kf_archive_unpack(d / "bad.zst", where.at("nv/sm86"), "nv/sm86", d / "bad");
        std::error_code ec;
        wrong += e.empty() ? read_dir(d / "bad") != want : std::filesystem::exists(d / "bad");
        seen  += !e.empty();
        std::filesystem::remove_all(d / "bad", ec);
    }
    check(wrong == 0 && seen > 50, "a damaged byte never gives other files (" + std::to_string(seen) + " refused)");
    err = ggml_kf_archive_unpack(d / "missing.zst", where.at("nv/sm86"), "nv/sm86", d / "missing");
    check(!err.empty() && !std::filesystem::exists(d / "missing") && ggml_kf_archive_folders(d / "missing.zst").empty(), "no archive: " + err);
    write(d / "other.zst", b0);
    check(ggml_kf_archive_folders(d / "other.zst").empty(), "a .zst without the table is not ours");
    write(d / "file", "x");
    err = ggml_kf_archive_unpack(z, where.at("nv/sm86"), "nv/sm86", d / "file" / "sm86");
    check(!err.empty(), "a place that cannot be written: " + err);
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? EXIT_FAILURE : EXIT_SUCCESS;
}
