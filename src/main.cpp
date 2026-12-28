#include <exception>
#include <iostream>
#include "weights.h"
using namespace std;
int main(int argc, char** argv)
{
    string path = argc > 1 ? argv[1] : "data/gpt2.bin";
    try
    {
        Weights w(path);
        const Config& c = w.config();
        cout << "MiniGPT-2 starting..." << endl;
        cout << "layers=" << c.n_layer << " width=" << c.n_embd << " heads=" << c.n_head
             << " context=" << c.n_ctx << " vocab=" << c.n_vocab << endl;
        cout << "loaded " << w.count() << " tensors from " << path << endl;
    }
    catch (const exception& e)
    {
        cerr << e.what() << endl;
        return 1;
    }
    return 0;
}