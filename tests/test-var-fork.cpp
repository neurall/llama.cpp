// every variable by its name (src/llama-var-fork.h): the text of numbers and lists, and what a variable refuses
#include "../src/llama-var-fork.h"

int main() {
    int bad = 0;
    const auto check = [&](const char * what, bool ok) { if (!ok) { printf("FAILED: %s\n", what); ++bad; } };
    uint32_t u = 128; bool b = false; double d = 0.5; std::vector<double> v = { 1.5, 2 }; std::vector<int> n = { 256, 512 };
    check("texts", llama_var_text_of(u) == "128" && llama_var_text_of(b) == "0" && llama_var_text_of(d) == "0.5" && llama_var_text_of(v) == "1.5;2" && llama_var_text_of(n) == "256;512");
    check("set numbers", llama_var_parse("256", u) && u == 256 && llama_var_parse("1", b) && b && llama_var_parse("-2.25", d) && d == -2.25);
    check("set a list", llama_var_parse("3;4.5;6", v) && v.size() == 3 && v[1] == 4.5);
    check("refused, the value stays", !llama_var_parse("", u) && !llama_var_parse("12x", u) && !llama_var_parse("-1", u) && u == 256 && !llama_var_parse("1;x", v) && v.size() == 3);
    printf(bad ? "variables by name: %d checks failed\n" : "variables by name: all checks passed\n", bad);
    return bad;
}
