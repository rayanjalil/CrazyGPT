#include "weights.h"
#include <cstring>
#include <fstream>
#include <stdexcept>
using namespace std;
Weights::Weights(const string& path)
{
    ifstream f(path, ios::binary | ios::ate);
    if (!f)
    {
        throw runtime_error("weights: cannot open " + path);
    }
    streamoff fileSize = f.tellg();
    if (fileSize < 36)
    {
        throw runtime_error("weights: file too small");
    }
    size_t size = (size_t)fileSize;
    f.seekg(0);
    storage.resize(size + 64);
    uintptr_t p = (uintptr_t)storage.data();
    p = (p + 63) & ~(uintptr_t)63;
    char* base = (char*)p;
    f.read(base, (streamsize)size);
    if (!f)
    {
        throw runtime_error("weights: read failed");
    }
    size_t pos = 0;
    auto need = [&](size_t n)
    {
        if (n > size || pos > size - n)
        {
            throw runtime_error("weights: file truncated");
        }
    };
    auto u32 = [&]()
    {
        need(4);
        uint32_t v;
        memcpy(&v, base + pos, 4);
        pos += 4;
        return v;
    };
    auto u64 = [&]()
    {
        need(8);
        uint64_t v;
        memcpy(&v, base + pos, 8);
        pos += 8;
        return v;
    };
    need(4);
    if (memcmp(base, "MGPT", 4) != 0)
    {
        throw runtime_error("weights: bad magic");
    }
    pos = 4;
    if (u32() != 1)
    {
        throw runtime_error("weights: unsupported version");
    }
    cfg.n_layer = u32();
    cfg.n_embd = u32();
    cfg.n_head = u32();
    cfg.n_ctx = u32();
    cfg.n_vocab = u32();
    uint32_t count = u32();
    index.reserve(count * 2);
    for (uint32_t t = 0; t < count; t++)
    {
        uint32_t nameLen = u32();
        if (nameLen == 0 || nameLen > 1024)
        {
            throw runtime_error("weights: bad name length");
        }
        need(nameLen);
        string name(base + pos, nameLen);
        pos += nameLen;
        uint32_t ndims = u32();
        if (ndims < 1 || ndims > 2)
        {
            throw runtime_error("weights: unsupported dims for " + name);
        }
        uint32_t d[2] = {1, 1};
        for (uint32_t k = 0; k < ndims; k++)
        {
            d[k] = u32();
        }
        TensorInfo info;
        if (ndims == 1)
        {
            info.rows = 1;
            info.cols = d[0];
        }
        else
        {
            info.rows = d[0];
            info.cols = d[1];
        }
        uint64_t offset = u64();
        uint64_t nbytes = u64();
        if (nbytes != (uint64_t)info.rows * info.cols * 4)
        {
            throw runtime_error("weights: size mismatch for " + name);
        }
        if (offset % 4 != 0 || nbytes > size || offset > size - nbytes)
        {
            throw runtime_error("weights: bad offset for " + name);
        }
        info.data = reinterpret_cast<const float*>(base + offset);
        if (!index.emplace(name, info).second)
        {
            throw runtime_error("weights: duplicate tensor " + name);
        }
    }
}
const TensorInfo& Weights::get(const string& name) const
{
    auto it = index.find(name);
    if (it == index.end())
    {
        throw runtime_error("weights: missing tensor " + name);
    }
    return it->second;
}
const TensorInfo& Weights::layer(int i, const string& suffix) const
{
    return get("h." + to_string(i) + "." + suffix);
}