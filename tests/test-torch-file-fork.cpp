#include "../tools/mtmd/torch-file-fork.h"

#include <cstdio>

#undef NDEBUG
#include <cassert>

static bool refused(const std::string & code) { try { torch_file::run(code); return false; } catch (const std::exception &) { return true; } }

int main(int argc, char ** argv) {
    using namespace std::string_literals;
    // {"a": tensor of 2 x 3 half values from the third one of storage "7"}
    const std::string storage = "(X\7\0\0\0storagectorch\nHalfStorage\nX\1\0\0\0" "7X\3\0\0\0cpuK\x20tQ"s, call = "ctorch._utils\n_rebuild_tensor_v2\n("s;
    const auto all = torch_file::run("\x80\2}q\0X\1\0\0\0" "a"s + call + storage + "K\2K\2K\3\x86K\3K\1\x86\x89" "ccollections\nOrderedDict\n)RtRs."s);
    assert(all->kind == torch_file::value::DICT && all->pairs.size() == 1 && all->pairs[0].first->text == "a");
    const auto & t = *all->pairs[0].second;
    assert(t.kind == torch_file::value::TENSOR && t.dtype == "F16" && t.text == "7" && t.number == 2 && t.shape == (std::vector<int64_t>{ 2, 3 }));
    assert(refused("\x80\2"s + call + storage + "K\0K\2K\3\x86K\1K\2\x86tR."s)); // turned: its values do not lie in order
    const auto other = torch_file::run("\x80\2" "cos\nsystem\n(X\4\0\0\0eviltR."s); // a call of anything else gives nothing and does nothing
    assert(other->kind == torch_file::value::OTHER);
    assert(refused(""s) && refused("\x80\2R."s) && refused("X\xff\xff\xff\xff" "a"s) && refused("h\5."s) && refused("\x01."s) && refused("(((."s) == false);
    for (int i = 1; i < argc; i++) { // files by hand
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        const auto list = torch_file::tensors(f, (uint64_t) f.tellg());
        std::printf("%s: %zu tensors, %s\n", argv[i], list.size(), list.begin().value().dump().c_str());
        std::ofstream(std::string("list.json")) << list.dump();
    }
    std::printf("ok\n");
    return 0;
}
