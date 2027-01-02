#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// The tensors of a .pth or .ckpt file, a zip archive whose list of tensors is a program for the pickle machine of Python. Only the steps that build lists, texts, numbers and tensors are
// known here, nothing that the file names is ever called. An unknown step is an error.

namespace torch_file {

// what a file calls a type, what a safetensors file calls it, and its bytes
inline const std::map<std::string, std::pair<std::string, uint64_t>> & types() {
    static const std::map<std::string, std::pair<std::string, uint64_t>> res = { { "torch FloatStorage", { "F32", 4 } }, { "torch HalfStorage", { "F16", 2 } }, { "torch BFloat16Storage", { "BF16", 2 } },
        { "torch DoubleStorage", { "F64", 8 } }, { "torch LongStorage", { "I64", 8 } }, { "torch IntStorage", { "I32", 4 } }, { "torch ByteStorage", { "U8", 1 } }, { "torch CharStorage", { "I8", 1 } },
        { "torch BoolStorage", { "BOOL", 1 } }, { "torch ComplexFloatStorage", { "C64", 8 } } };
    return res;
}

struct value;
using ref = std::shared_ptr<value>;
struct value {
    enum kind_t { NONE, NUMBER, TEXT, NAME, LIST, DICT, STORAGE, TENSOR, OTHER, MARK } kind = NONE;
    int64_t number = 0;
    std::string text;                           // TEXT, NAME: "module name", STORAGE: its entry in the archive, TENSOR: that of its storage
    std::string dtype;                          // STORAGE, TENSOR
    std::vector<ref> items;                     // LIST
    std::vector<std::pair<ref, ref>> pairs;     // DICT
    std::vector<int64_t> shape;                 // TENSOR
};

inline ref make(value::kind_t kind) { auto v = std::make_shared<value>(); v->kind = kind; return v; }

inline const value & expect(const ref & v, value::kind_t kind) {
    if (!v || v->kind != kind) { throw std::runtime_error("the list of tensors is not as expected"); }
    return *v;
}

// what the program leaves
inline ref run(const std::string & code) {
    std::vector<ref> stack;
    std::map<uint32_t, ref> memo;
    size_t at = 0;
    auto bytes = [&](size_t n) {
        if (n > code.size() - at) { throw std::runtime_error("the list of tensors ends too early"); }
        const char * p = code.data() + at;
        at += n;
        return p;
    };
    auto number = [&](size_t n) { uint64_t v = 0; const char * p = bytes(n); for (size_t i = 0; i < n; i++) { v |= (uint64_t) (uint8_t) p[i] << 8 * i; } return v; };
    auto pop = [&]() { if (stack.empty()) { throw std::runtime_error("the list of tensors is broken"); } ref v = stack.back(); stack.pop_back(); return v; };
    auto top = [&]() { if (stack.empty()) { throw std::runtime_error("the list of tensors is broken"); } return stack.back(); };
    auto to_mark = [&]() { std::vector<ref> res; for (ref v = pop(); v->kind != value::MARK; v = pop()) { res.insert(res.begin(), v); } return res; };
    auto push_number = [&](int64_t n) { ref v = make(value::NUMBER); v->number = n; stack.push_back(v); };
    auto push_text = [&](size_t n) { const char * p = bytes(n); ref v = make(value::TEXT); v->text.assign(p, n); stack.push_back(v); };
    auto push_list = [&](std::vector<ref> items) { ref v = make(value::LIST); v->items = std::move(items); stack.push_back(v); };
    auto add_pairs = [&](const std::vector<ref> & items) {
        ref to = top();
        for (size_t i = 0; i + 1 < items.size() && to->kind == value::DICT; i += 2) { to->pairs.push_back({ items[i], items[i + 1] }); }
    };
    while (true) {
        const uint8_t op = (uint8_t) *bytes(1);
        switch (op) {
            case 0x80: bytes(1); break;                                   // version
            case 0x95: bytes(8); break;                                   // length of a frame
            case '(':  stack.push_back(make(value::MARK)); break;
            case 'N':  stack.push_back(make(value::NONE)); break;
            case 0x88: push_number(1); break;
            case 0x89: push_number(0); break;
            case 'K':  push_number((int64_t) number(1)); break;
            case 'M':  push_number((int64_t) number(2)); break;
            case 'J':  push_number((int32_t) number(4)); break;
            case 0x8a: {                                                  // a whole number of any length
                const size_t n = number(1);
                if (n > 8) { throw std::runtime_error("a number in the list of tensors is too large"); }
                const uint64_t v = number(n);
                push_number(n > 0 && n < 8 && (v >> (8 * n - 1) & 1) ? (int64_t) (v | ~uint64_t(0) << 8 * n) : (int64_t) v);
            } break;
            case 'G':  bytes(8); stack.push_back(make(value::OTHER)); break; // a broken number: no tensor needs one
            case 'X':  push_text(number(4)); break;
            case 0x8c: push_text(number(1)); break;
            case '}':  stack.push_back(make(value::DICT)); break;
            case ']':  case ')': push_list({}); break;
            case 't':  push_list(to_mark()); break;
            case 0x85: { ref a = pop(); push_list({ a }); } break;
            case 0x86: { ref b = pop(), a = pop(); push_list({ a, b }); } break;
            case 0x87: { ref c = pop(), b = pop(), a = pop(); push_list({ a, b, c }); } break;
            case 'q':  memo[(uint32_t) number(1)] = top(); break;
            case 'r':  memo[(uint32_t) number(4)] = top(); break;
            case 0x94: { const uint32_t n = (uint32_t) memo.size(); memo[n] = top(); } break;
            case 'h':  case 'j': {
                const auto it = memo.find((uint32_t) number(op == 'h' ? 1 : 4));
                if (it == memo.end()) { throw std::runtime_error("the list of tensors is broken"); }
                stack.push_back(it->second);
            } break;
            case 'a':  { ref v = pop(); top()->items.push_back(v); } break;
            case 'e':  { auto items = to_mark(); ref to = top(); to->items.insert(to->items.end(), items.begin(), items.end()); } break;
            case 's':  { ref v = pop(), k = pop(); add_pairs({ k, v }); } break;
            case 'u':  { auto items = to_mark(); add_pairs(items); } break;
            case 'b':  pop(); break;                                      // more about an object: nothing of it is a tensor
            case 'c':  {                                                  // the name of a function or a type
                ref v = make(value::NAME);
                for (int i = 0; i < 2; i++) {
                    const size_t end = code.find('\n', at);
                    if (end == std::string::npos) { throw std::runtime_error("the list of tensors is broken"); }
                    v->text += (i ? " " : "") + code.substr(at, end - at);
                    at = end + 1;
                }
                stack.push_back(v);
            } break;
            case 0x93: { ref name = pop(), module = pop(); ref v = make(value::NAME); v->text = expect(module, value::TEXT).text + " " + expect(name, value::TEXT).text; stack.push_back(v); } break;
            case 'Q':  {                                                  // ("storage", its type, its entry, the device, numbers)
                const ref given = pop();
                const auto & of = expect(given, value::LIST).items;
                if (of.size() < 5 || types().count(expect(of[1], value::NAME).text) == 0) { throw std::runtime_error("a tensor has an unknown type"); }
                ref v = make(value::STORAGE);
                v->dtype = types().at(of[1]->text).first;
                v->text  = expect(of[2], value::TEXT).text;
                stack.push_back(v);
            } break;
            case 'R':  {                                                  // a call: of all functions only the one that makes a tensor means something, a dictionary with an order is one
                const ref given = pop(), name = pop();
                const std::string what = name->kind == value::NAME ? name->text : "";
                const auto & of = expect(given, value::LIST).items;
                if (what == "torch._utils _rebuild_tensor_v2") {
                    if (of.size() < 4) { throw std::runtime_error("a tensor is broken"); }
                    ref v = make(value::TENSOR);
                    v->text   = expect(of[0], value::STORAGE).text;
                    v->dtype  = of[0]->dtype;
                    v->number = expect(of[1], value::NUMBER).number; // where it begins in its storage, in values
                    int64_t step = 1;
                    const auto & shape = expect(of[2], value::LIST).items, & steps = expect(of[3], value::LIST).items;
                    if (steps.size() != shape.size()) { throw std::runtime_error("a tensor is broken"); }
                    for (const auto & n : shape) { v->shape.push_back(expect(n, value::NUMBER).number); }
                    for (size_t i = shape.size(); i-- > 0;) {
                        if (v->shape[i] < 0 || (v->shape[i] > 1 && expect(steps[i], value::NUMBER).number != step)) { throw std::runtime_error("the values of a tensor do not lie in order"); }
                        step *= v->shape[i];
                    }
                    stack.push_back(v);
                } else if (what == "torch._utils _rebuild_parameter" && !of.empty()) {
                    stack.push_back(of[0]);
                } else {
                    stack.push_back(make(what == "collections OrderedDict" ? value::DICT : value::OTHER));
                }
            } break;
            case '.':  return pop();
            default:   throw std::runtime_error("the list of tensors has the unknown step " + std::to_string(op));
        }
    }
}

struct entry { uint64_t from = 0, size = 0; };

// the files of a zip archive and where their bytes are
inline std::map<std::string, entry> entries(std::ifstream & f, uint64_t size) {
    auto read = [&](uint64_t from, uint64_t n) {
        if (from > size || n > size - from || n > (uint64_t(1) << 30)) { throw std::runtime_error("the archive is broken"); }
        std::string res(n, 0);
        f.clear();
        if (!f.seekg((std::streamoff) from) || !f.read(&res[0], (std::streamsize) n)) { throw std::runtime_error("the archive cannot be read"); }
        return res;
    };
    auto number = [](const std::string & s, size_t at, size_t n) {
        if (at > s.size() || n > s.size() - at) { throw std::runtime_error("the archive is broken"); }
        uint64_t v = 0;
        for (size_t i = 0; i < n; i++) { v |= (uint64_t) (uint8_t) s[at + i] << 8 * i; }
        return v;
    };
    const uint64_t n_tail = std::min<uint64_t>(size, 65536 + 22 + 20);
    const std::string tail = read(size - n_tail, n_tail);
    const size_t end = tail.rfind("PK\5\6");
    if (end == std::string::npos) { throw std::runtime_error("the archive has no end"); }
    uint64_t n_list = number(tail, end + 12, 4), list_from = number(tail, end + 16, 4);
    if (end >= 20 && tail.compare(end - 20, 4, "PK\6\7") == 0) { // of a large archive
        const std::string wide = read(number(tail, end - 20 + 8, 8), 56);
        n_list    = number(wide, 40, 8);
        list_from = number(wide, 48, 8);
    }
    const std::string list = read(list_from, n_list);
    std::map<std::string, entry> res;
    for (size_t at = 0; at + 46 <= list.size() && list.compare(at, 4, "PK\1\2") == 0;) {
        const size_t n_name = number(list, at + 28, 2), n_extra = number(list, at + 30, 2), n_note = number(list, at + 32, 2);
        entry e;
        const uint64_t small_size = number(list, at + 24, 4), small_from = number(list, at + 42, 4);
        e.size = small_size;
        uint64_t head = small_from;
        const uint64_t packed = number(list, at + 10, 2);
        if (n_name > list.size() - at - 46) { throw std::runtime_error("the archive is broken"); }
        const std::string name = list.substr(at + 46, n_name);
        for (size_t x = at + 46 + n_name, stop = x + n_extra; x + 4 <= stop;) {
            const uint64_t id = number(list, x, 2), n = number(list, x + 2, 2);
            size_t v = x + 4;
            if (id == 1) { // sizes that need 8 bytes, only those
                if (small_size == 0xffffffffu) { e.size = number(list, v, 8); v += 8; }
                if (number(list, at + 20, 4) == 0xffffffffu) { v += 8; }
                if (small_from == 0xffffffffu) { head = number(list, v, 8); }
            }
            x += 4 + n;
        }
        const std::string begin = read(head, 30);
        e.from = head + 30 + number(begin, 26, 2) + number(begin, 28, 2);
        if (packed != 0) { throw std::runtime_error("the archive is packed"); }
        if (e.from > size || e.size > size - e.from) { throw std::runtime_error("the archive ends too early"); }
        res[name] = e;
        at += 46 + n_name + n_extra + n_note;
    }
    return res;
}

// the same list as in a safetensors file, places from the start of the file
inline nlohmann::json tensors(std::ifstream & f, uint64_t size) {
    std::map<std::string, uint64_t> widths;
    for (const auto & [name, type] : types()) { widths.insert(type); }
    const auto files = entries(f, size);
    std::string top, code;
    for (const auto & [name, e] : files) {
        const std::string end = "data.pkl";
        if (name.size() >= end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0) {
            top = name.substr(0, name.size() - end.size());
            if (e.size > (uint64_t(1) << 28)) { throw std::runtime_error("the list of tensors is too long"); }
            code.resize(e.size);
            f.clear();
            if (!f.seekg((std::streamoff) e.from) || !f.read(&code[0], (std::streamsize) e.size)) { throw std::runtime_error("the list of tensors cannot be read"); }
        }
    }
    if (code.empty()) { throw std::runtime_error("the archive has no list of tensors"); }
    ref all = run(code);
    for (const char * name : { "params_ema", "params", "state_dict", "model_state_dict", "model" }) { // the average of the training first
        if (all->kind != value::DICT) { break; }
        ref in;
        for (const auto & [k, v] : all->pairs) { if (k->kind == value::TEXT && k->text == name && v->kind == value::DICT) { in = v; } }
        if (in && name == std::string("model")) { // a file with all networks of a model: their names stay apart
            ref both = make(value::DICT);
            bool several = false;
            for (const auto & [k, v] : all->pairs) {
                if (k->kind != value::TEXT || v->kind != value::DICT) { continue; }
                several = several || k->text == "conditioner";
                for (const auto & [of, x] : v->pairs) {
                    if (of->kind != value::TEXT || x->kind != value::TENSOR) { continue; }
                    ref full = make(value::TEXT);
                    full->text = k->text + "." + of->text;
                    both->pairs.push_back({ full, x });
                }
            }
            if (several) { in = both; }
        }
        if (in) { all = in; break; }
    }
    nlohmann::json res = nlohmann::json::object();
    for (const auto & [k, v] : expect(all, value::DICT).pairs) {
        if (k->kind != value::TEXT || v->kind != value::TENSOR) { continue; }
        const auto at = files.find(top + "data/" + v->text);
        if (at == files.end()) { throw std::runtime_error("the values of " + k->text + " are missing"); }
        uint64_t n = widths.at(v->dtype);
        const uint64_t from = (uint64_t) v->number * n;
        for (int64_t d : v->shape) {
            if (d > 0 && n > size / (uint64_t) d) { throw std::runtime_error(k->text + " is larger than its file"); }
            n *= (uint64_t) d;
        }
        if (v->number < 0 || from > at->second.size || n > at->second.size - from) { throw std::runtime_error("the values of " + k->text + " are missing"); }
        res[k->text] = { { "dtype", v->dtype }, { "shape", v->shape }, { "data_offsets", { at->second.from + from, at->second.from + from + n } } };
    }
    return res;
}

} // namespace torch_file
