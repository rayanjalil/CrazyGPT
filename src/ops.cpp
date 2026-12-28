#include "ops.h"
#include <cmath>
using namespace std;
float dot(const float* a, const float* b, size_t n)
{
    const size_t LANES = 16;
    float sum[LANES] = {0};
    size_t i = 0;
    for (; i + LANES <= n; i += LANES)
    {
        for (size_t k = 0; k < LANES; k++)
        {
            sum[k] += a[i + k] * b[i + k];
        }
    }
    float total = 0.0f;
    for (size_t k = 0; k < LANES; k++)
    {
        total += sum[k];
    }
    for (; i < n; i++)
    {
        total += a[i] * b[i];
    }
    return total;
}
void add(float* y, const float* x, size_t n)
{
    for (size_t i = 0; i < n; i++)
    {
        y[i] += x[i];
    }
}
void linear(const float* x, const TensorInfo& W, const TensorInfo& b, float* y)
{
    size_t in = W.rows;
    size_t out = W.cols;
    for (size_t j = 0; j < out; j++)
    {
        y[j] = b.data[j];
    }
    size_t i = 0;
    for (; i + 4 <= in; i += 4)
    {
        const float* r0 = W.data + i * out;
        const float* r1 = r0 + out;
        const float* r2 = r1 + out;
        const float* r3 = r2 + out;
        float x0 = x[i];
        float x1 = x[i + 1];
        float x2 = x[i + 2];
        float x3 = x[i + 3];
        for (size_t j = 0; j < out; j++)
        {
            y[j] += x0 * r0[j] + x1 * r1[j] + x2 * r2[j] + x3 * r3[j];
        }
    }
    for (; i < in; i++)
    {
        const float* r = W.data + i * out;
        for (size_t j = 0; j < out; j++)
        {
            y[j] += x[i] * r[j];
        }
    }
}
void matvec(const TensorInfo& W, const float* x, float* y)
{
    for (size_t r = 0; r < W.rows; r++)
    {
        y[r] = dot(W.data + r * W.cols, x, W.cols);
    }
}
void layerNorm(const float* x, const TensorInfo& gamma, const TensorInfo& beta, float* y)
{
    size_t n = gamma.cols;
    float mean = 0.0f;
    for (size_t i = 0; i < n; i++)
    {
        mean += x[i];
    }
    mean /= n;
    float var = 0.0f;
    for (size_t i = 0; i < n; i++)
    {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= n;
    float scale = 1.0f / sqrt(var + 1e-5f);
    for (size_t i = 0; i < n; i++)
    {
        y[i] = (x[i] - mean) * scale * gamma.data[i] + beta.data[i];
    }
}
void gelu(float* x, size_t n)
{
    const float c = 0.7978845608f;
    for (size_t i = 0; i < n; i++)
    {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanh(c * (v + 0.044715f * v * v * v)));
    }
}
void softmax(float* x, size_t n)
{
    float mx = x[0];
    for (size_t i = 1; i < n; i++)
    {
        if (x[i] > mx)
        {
            mx = x[i];
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++)
    {
        x[i] = exp(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; i++)
    {
        x[i] *= inv;
    }
}