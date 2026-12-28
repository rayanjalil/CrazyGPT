#pragma once
#include <cstddef>
#include "weights.h"
using namespace std;
float dot(const float* a, const float* b, size_t n);
void add(float* y, const float* x, size_t n);
void linear(const float* x, const TensorInfo& W, const TensorInfo& b, float* y);
void matvec(const TensorInfo& W, const float* x, float* y);
void layerNorm(const float* x, const TensorInfo& gamma, const TensorInfo& beta, float* y);
void gelu(float* x, size_t n);
void softmax(float* x, size_t n);