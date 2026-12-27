#include "kfile-archive-fork.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

// zstd in this file only, its names hidden: another library of the process (a driver, libcurl) may bring its own
#if defined(__GNUC__) && !defined(_WIN32)
#    define ZSTDLIB_VISIBLE      __attribute__((visibility("hidden")))
#    define ZSTDERRORLIB_VISIBLE __attribute__((visibility("hidden")))
#    pragma GCC visibility push(hidden)
#    include "../../../vendor/zstd/zstd.c"
#    pragma GCC visibility pop
#else
#    include "../../../vendor/zstd/zstd.c"
#endif

std::map<std::string, ggml_kf_block> ggml_kf_archive_folders(const std::filesystem::path & archive) {
    // the table is a frame zstd's readers pass over (magic, size, then text): a line a block, "<bytes> <folder> <folder> ...", the blocks in this order behind it
    std::map<std::string, ggml_kf_block> out;
    std::ifstream in(archive, std::ios::binary);
    uint32_t      head[2] = {};
    if (!in.read((char *) head, 8) || head[0] != ZSTD_MAGIC_SKIPPABLE_START || head[1] > (1 << 20)) {
        return out;
    }
    std::string text(head[1], '\0');
    if (!in.read(&text[0], (std::streamsize) text.size())) {
        return out;
    }
    std::istringstream lines(text);
    uint64_t           at = 8 + text.size();
    for (std::string line; std::getline(lines, line);) {
        std::istringstream l(line);
        uint64_t           size = 0;
        l >> size;
        for (std::string f; l >> f;) { out[f] = { at, size }; }
        at += size;
    }
    return out;
}

std::vector<char> ggml_kf_fatbin_pack(std::vector<char> b) {
    // 16 bytes (magic, version, header size, bytes behind it), then per image its header (kind, version, header size at 4, payload size at 8, packed size at 16, flags at 40,
    // unpacked size at 56) and the payload. Every file of ours holds one image
    constexpr size_t   H0 = 16;
    constexpr uint64_t PACKED_LZ4 = 0x2000, PACKED_ZSTD = 0x8000;
    uint32_t magic = 0, hs = 0;
    uint64_t rest = 0, size = 0, flags = 0;
    if (b.size() < H0 + 64) {
        return b;
    }
    memcpy(&magic, b.data(), 4);
    memcpy(&rest, b.data() + 8, 8);
    memcpy(&hs, b.data() + H0 + 4, 4);
    memcpy(&size, b.data() + H0 + 8, 8);
    memcpy(&flags, b.data() + H0 + 40, 8);
    if (magic != 0xBA55ED50u || rest != b.size() - H0 || hs < 64 || hs > rest || size != rest - hs || size < 4 || (flags & (PACKED_LZ4 | PACKED_ZSTD)) ||
        memcmp(b.data() + H0 + hs, "\x7f" "ELF", 4) != 0) {
        return b;
    }
    std::vector<char> out(H0 + hs + ZSTD_compressBound(size) + 8, 0);
    const size_t n = ZSTD_compress(out.data() + H0 + hs, out.size() - H0 - hs - 8, b.data() + H0 + hs, size, 3);
    if (ZSTD_isError(n) || n >= size || n > UINT32_MAX) {
        return b;
    }
    const uint64_t padded = (n + 7) / 8 * 8, all = hs + padded;
    const uint32_t n32    = (uint32_t) n;
    memcpy(out.data(), b.data(), H0 + hs);
    flags |= PACKED_ZSTD;
    memcpy(out.data() + 8, &all, 8);
    memcpy(out.data() + H0 + 8, &padded, 8);
    memcpy(out.data() + H0 + 16, &n32, 4);
    memcpy(out.data() + H0 + 40, &flags, 8);
    memcpy(out.data() + H0 + 56, &size, 8);
    out.resize(H0 + all);
    return out;
}

namespace {

struct unpacker {   // a block's bytes in order
    std::ifstream     in;
    uint64_t          left = 0;        // of the block, still in the file
    ZSTD_DStream *    z = ZSTD_createDStream();
    std::vector<char> ib = std::vector<char>(1 << 20), ob = std::vector<char>(1 << 20);
    ZSTD_inBuffer     i  = { nullptr, 0, 0 };
    size_t            o0 = 0, o1 = 0;
    bool              whole = false;   // the block's end was reached, its checksum right
    std::string       err;

    ~unpacker() { ZSTD_freeDStream(z); }

    bool more() {   // the next piece into ob; false at the end or on an error (err)
        while (true) {
            if (i.pos == i.size) {
                in.read(ib.data(), (std::streamsize) std::min<uint64_t>(ib.size(), left));
                i = { ib.data(), (size_t) in.gcount(), 0 };
                left -= i.size;
                if (i.size == 0) {
                    if (!whole) { err = "cut short"; }
                    return false;
                }
            }
            ZSTD_outBuffer o = { ob.data(), ob.size(), 0 };
            const size_t   r = ZSTD_decompressStream(z, &o, &i);
            if (ZSTD_isError(r)) {
                err = std::string("damaged (") + ZSTD_getErrorName(r) + ")";
                return false;
            }
            whole = r == 0;
            o0 = 0;
            o1 = o.pos;
            if (o1 > 0) { return true; }
        }
    }

    bool get(char * dst, uint64_t n) {   // n bytes to dst, nullptr: passed over
        while (n > 0) {
            if (o0 == o1 && !more()) {
                if (err.empty()) { err = "cut short"; }
                return false;
            }
            const size_t k = (size_t) std::min<uint64_t>(n, o1 - o0);
            if (dst) { memcpy(dst, ob.data() + o0, k); dst += k; }
            o0 += k;
            n  -= k;
        }
        return true;
    }
};

struct member { std::string name; std::vector<char> data; };

// the files packed and written, one thread each; false: one could not be written
bool write_all(std::vector<member> & ms, const std::filesystem::path & to) {
    std::atomic<bool>        ok{ true };
    std::vector<std::thread> ts;
    for (member & m : ms) {
        ts.emplace_back([&ok, &m, &to] {
            const std::vector<char> b = ggml_kf_fatbin_pack(std::move(m.data));
            std::ofstream           f(to / m.name, std::ios::binary);
            f.write(b.data(), (std::streamsize) b.size());
            f.close();
            if (!f) { ok = false; }
        });
    }
    for (std::thread & t : ts) { t.join(); }
    ms.clear();
    return ok;
}

std::string unpack(const std::filesystem::path & archive, const ggml_kf_block & block, const std::string & folder, const std::filesystem::path & to) {
    unpacker u;
    u.in.open(archive, std::ios::binary);
    u.in.seekg((std::streamoff) block.offset);
    u.left = block.size;
    if (!u.in) {
        return archive.string() + " cannot be read";
    }
    const size_t        n_thr = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<member> ms;
    size_t              held = 0, n_files = 0;
    while (u.o0 < u.o1 || u.more()) {   // tar: a 512-byte header (name at 0, size in octal at 124, type at 156), the content filled up to 512 bytes; the last block ends with empty ones
        char h[513] = {};
        if (!u.get(h, 512)) {
            return archive.string() + " is " + u.err;
        }
        if (h[0] == 0) {
            continue;
        }
        const std::string name(h, strnlen(h, 100));
        const uint64_t    size = strtoull(std::string(h + 124, 12).c_str(), nullptr, 8), fill = (512 - size % 512) % 512;
        const std::string file = name.compare(0, folder.size() + 1, folder + "/") == 0 ? name.substr(folder.size() + 1) : "";
        const bool        mine = (h[156] == '0' || h[156] == 0) && !file.empty() && file.find_first_of("/\\:") == std::string::npos && file[0] != '.';
        if (mine) {
            ms.push_back({ file, std::vector<char>(size) });
            held += size;
            ++n_files;
        }
        if (!u.get(mine ? ms.back().data.data() : nullptr, size) || !u.get(nullptr, fill)) {
            return archive.string() + " is " + u.err;
        }
        if ((ms.size() >= n_thr || held >= (64u << 20)) && (held = 0, !write_all(ms, to))) {
            return "cannot write into " + to.string() + " (disk full?)";
        }
    }
    if (!u.err.empty()) {   // read to its end: the checksum of the block is right otherwise
        return archive.string() + " is " + u.err;
    }
    if (!write_all(ms, to)) {
        return "cannot write into " + to.string() + " (disk full?)";
    }
    return n_files ? "" : archive.string() + " holds no " + folder;
}

}  // namespace

std::string ggml_kf_archive_unpack(const std::filesystem::path & archive, const ggml_kf_block & block, const std::string & folder, const std::filesystem::path & to) {
    std::error_code ec;
    std::filesystem::create_directories(to, ec);
    if (ec) {
        return "cannot make " + to.string() + ": " + ec.message();
    }
    const std::string err = unpack(archive, block, folder, to);
    if (!err.empty()) {
        std::filesystem::remove_all(to, ec);
    }
    return err;
}
