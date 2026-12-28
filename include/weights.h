#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
struct Config 
{
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_ctx = 0;
    uint32_t n_vocab = 0;
};
struct TensorInfo 
{
    const float* data = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    size_t size() const 
    { 
        return (size_t)rows * cols; 
    }
};
class Weights 
{
public:
    explicit Weights(const string& path);
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;
    Weights(Weights&&) = default;
    Weights& operator=(Weights&&) = default;
    const Config& config() const 
    { 
        return cfg; 
    }
    size_t count() const 
    { 
        return index.size(); 
    }
    bool has(const string& name) const 
    { 
        return index.count(name) != 0; 
    }
    const TensorInfo& get(const string& name) const;
    const TensorInfo& layer(int i, const string& suffix) const;
    const unordered_map<string, TensorInfo>& all() const 
    { 
        return index; 
    }
private:
    Config cfg;
    vector<char> storage;
    unordered_map<string, TensorInfo> index;
};