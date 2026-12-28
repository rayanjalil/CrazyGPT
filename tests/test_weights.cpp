#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include "weights.h"
using namespace std;
static bool ok = true;
static void check(bool cond, const string& what)
{
    if (!cond)
    {
        cout << "FAILED: " << what << endl;
        ok = false;
    }
}
static bool throws(const string& path)
{
    try
    {
        Weights w(path);
    }
    catch (const exception&)
    {
        return true;
    }
    return false;
}
int main(int argc, char** argv)
{
    string path = argc > 1 ? argv[1] : "data/gpt2.bin";
    Weights w(path);
    const Config& c = w.config();
    check(c.n_layer == 12 && c.n_embd == 768 && c.n_head == 12, "config layers/width/heads");
    check(c.n_ctx == 1024 && c.n_vocab == 50257, "config context/vocab");
    check(w.count() == 148, "tensor count is 148");
    size_t total = 0;
    for (const auto& kv : w.all())
    {
        total += kv.second.size();
        check(((uintptr_t)kv.second.data) % 64 == 0, "64-byte alignment of " + kv.first);
    }
    check(total == 124439808, "total weights is 124,439,808");
    const TensorInfo& wte = w.get("wte.weight");
    const TensorInfo& wpe = w.get("wpe.weight");
    check(wte.rows == 50257 && wte.cols == 768, "wte shape");
    check(wpe.rows == 1024 && wpe.cols == 768, "wpe shape");
    check(w.get("ln_f.weight").rows == 1 && w.get("ln_f.weight").cols == 768, "ln_f.weight shape");
    check(w.layer(0, "attn.c_attn.weight").rows == 768 && w.layer(0, "attn.c_attn.weight").cols == 2304, "c_attn.weight shape");
    check(w.layer(0, "attn.c_attn.bias").rows == 1 && w.layer(0, "attn.c_attn.bias").cols == 2304, "c_attn.bias shape");
    check(w.layer(11, "mlp.c_fc.weight").rows == 768 && w.layer(11, "mlp.c_fc.weight").cols == 3072, "c_fc.weight shape");
    check(w.layer(11, "mlp.c_proj.weight").rows == 3072 && w.layer(11, "mlp.c_proj.weight").cols == 768, "mlp c_proj.weight shape");
    check(&w.layer(3, "ln_1.bias") == &w.get("h.3.ln_1.bias"), "layer() matches get()");
    const char* suffixes[12] = {"ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                                "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                                "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"};
    for (int i = 0; i < 12; i++)
    {
        for (const char* s : suffixes)
        {
            check(w.has("h." + to_string(i) + "." + s), "layer " + to_string(i) + " has " + s);
        }
    }
    check(!w.has("lm_head.weight"), "no separate lm_head (output uses wte)");
    check(!w.has("h.0.attn.bias"), "mask buffers are not in the file");
    bool missing = false;
    try
    {
        w.get("nothing.here");
    }
    catch (const exception&)
    {
        missing = true;
    }
    check(missing, "missing tensor throws");
    check(throws("no_such_file.bin"), "missing file throws");
    {
        ofstream bad("weights_bad_test.bin", ios::binary);
        string junk(200, 'x');
        bad << junk;
    }
    check(throws("weights_bad_test.bin"), "bad magic throws");
    {
        ifstream in(path, ios::binary);
        string head(1000, '\0');
        in.read(&head[0], 1000);
        ofstream cut("weights_bad_test.bin", ios::binary);
        cut.write(head.data(), 1000);
    }
    check(throws("weights_bad_test.bin"), "truncated file throws");
    remove("weights_bad_test.bin");
    cout << setprecision(9);
    cout << "wte[0][0..2] = " << wte.data[0] << " " << wte.data[1] << " " << wte.data[2] << endl;
    cout << "wte[last][last] = " << wte.data[wte.size() - 1] << endl;
    cout << (ok ? "weights tests passed" : "weights tests FAILED") << endl;
    return ok ? 0 : 1;
}