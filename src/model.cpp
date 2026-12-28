#include "model.h"
#include <cmath>
#include <stdexcept>
#include "ops.h"
using namespace std;
Model::Model(const Weights& w)
{
    cfg = w.config();
    wte = w.get("wte.weight");
    wpe = w.get("wpe.weight");
    lnfW = w.get("ln_f.weight");
    lnfB = w.get("ln_f.bias");
    blocks.resize(cfg.n_layer);
    for (int i = 0; i < (int)cfg.n_layer; i++)
    {
        Block& b = blocks[i];
        b.ln1W = w.layer(i, "ln_1.weight");
        b.ln1B = w.layer(i, "ln_1.bias");
        b.attnW = w.layer(i, "attn.c_attn.weight");
        b.attnB = w.layer(i, "attn.c_attn.bias");
        b.attnOutW = w.layer(i, "attn.c_proj.weight");
        b.attnOutB = w.layer(i, "attn.c_proj.bias");
        b.ln2W = w.layer(i, "ln_2.weight");
        b.ln2B = w.layer(i, "ln_2.bias");
        b.fcW = w.layer(i, "mlp.c_fc.weight");
        b.fcB = w.layer(i, "mlp.c_fc.bias");
        b.mlpOutW = w.layer(i, "mlp.c_proj.weight");
        b.mlpOutB = w.layer(i, "mlp.c_proj.bias");
    }
    size_t d = cfg.n_embd;
    x.resize(d);
    norm.resize(d);
    qkv.resize(3 * d);
    mixed.resize(d);
    out.resize(d);
    hidden.resize(4 * d);
    scores.resize(cfg.n_ctx);
    logits.resize(cfg.n_vocab);
}
const float* Model::forward(int token, int position)
{
    if (token < 0 || token >= (int)cfg.n_vocab)
    {
        throw runtime_error("model: token out of range");
    }
    if (position < 0 || position >= (int)cfg.n_ctx)
    {
        throw runtime_error("model: position out of range");
    }
    if (position > len)
    {
        throw runtime_error("model: position skips tokens");
    }
    size_t d = cfg.n_embd;
    const float* meaning = wte.data + (size_t)token * d;
    const float* place = wpe.data + (size_t)position * d;
    for (size_t i = 0; i < d; i++)
    {
        x[i] = meaning[i] + place[i];
    }
    for (Block& b : blocks)
    {
        layerNorm(x.data(), b.ln1W, b.ln1B, norm.data());
        attention(b, position);
        add(x.data(), out.data(), d);
        layerNorm(x.data(), b.ln2W, b.ln2B, norm.data());
        mlp(b);
        add(x.data(), out.data(), d);
    }
    len = position + 1;
    layerNorm(x.data(), lnfW, lnfB, norm.data());
    matvec(wte, norm.data(), logits.data());
    return logits.data();
}
void Model::attention(Block& b, int position)
{
    size_t d = cfg.n_embd;
    size_t heads = cfg.n_head;
    size_t hd = d / heads;
    linear(norm.data(), b.attnW, b.attnB, qkv.data());
    const float* q = qkv.data();
    const float* k = q + d;
    const float* v = k + d;
    b.keys.resize((size_t)position * d);
    b.values.resize((size_t)position * d);
    b.keys.insert(b.keys.end(), k, k + d);
    b.values.insert(b.values.end(), v, v + d);
    size_t count = (size_t)position + 1;
    float scale = 1.0f / sqrt((float)hd);
    for (size_t h = 0; h < heads; h++)
    {
        size_t start = h * hd;
        for (size_t t = 0; t < count; t++)
        {
            scores[t] = dot(q + start, b.keys.data() + t * d + start, hd) * scale;
        }
        softmax(scores.data(), count);
        float* m = mixed.data() + start;
        for (size_t i = 0; i < hd; i++)
        {
            m[i] = 0.0f;
        }
        for (size_t t = 0; t < count; t++)
        {
            const float* val = b.values.data() + t * d + start;
            float s = scores[t];
            for (size_t i = 0; i < hd; i++)
            {
                m[i] += s * val[i];
            }
        }
    }
    linear(mixed.data(), b.attnOutW, b.attnOutB, out.data());
}
void Model::mlp(const Block& b)
{
    linear(norm.data(), b.fcW, b.fcB, hidden.data());
    gelu(hidden.data(), hidden.size());
    linear(hidden.data(), b.mlpOutW, b.mlpOutB, out.data());
}