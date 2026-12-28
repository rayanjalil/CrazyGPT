#pragma once
#include <vector>
#include "weights.h"
using namespace std;
struct Block
{
    TensorInfo ln1W, ln1B;
    TensorInfo attnW, attnB;
    TensorInfo attnOutW, attnOutB;
    TensorInfo ln2W, ln2B;
    TensorInfo fcW, fcB;
    TensorInfo mlpOutW, mlpOutB;
    vector<float> keys;
    vector<float> values;
};
class Model
{
public:
    explicit Model(const Weights& w);
    const float* forward(int token, int position);
    int length() const
    {
        return len;
    }
    int vocabSize() const
    {
        return (int)cfg.n_vocab;
    }
private:
    void attention(Block& b, int position);
    void mlp(const Block& b);
    Config cfg;
    int len = 0;
    TensorInfo wte, wpe, lnfW, lnfB;
    vector<Block> blocks;
    vector<float> x, norm, qkv, mixed, out, hidden, scores, logits;
};