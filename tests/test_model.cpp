#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "model.h"
using namespace std;
static int best(const float* s, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++)
    {
        if (s[i] > s[b])
        {
            b = i;
        }
    }
    return b;
}
static bool rejects(Model& m, int token, int position)
{
    try
    {
        m.forward(token, position);
    }
    catch (const exception&)
    {
        return true;
    }
    return false;
}
int main()
{
    ifstream f("data/reference.bin", ios::binary);
    char magic[4] = {0};
    uint32_t head[3] = {0};
    f.read(magic, 4);
    f.read((char*)head, 12);
    if (!f || memcmp(magic, "MREF", 4) != 0)
    {
        cout << "run python tools/reference.py first" << endl;
        return 1;
    }
    vector<int32_t> ids(head[0]);
    vector<int32_t> answer(head[2]);
    vector<float> want((size_t)head[0] * head[1]);
    f.read((char*)ids.data(), ids.size() * 4);
    f.read((char*)answer.data(), answer.size() * 4);
    f.read((char*)want.data(), want.size() * 4);
    if (!f)
    {
        cout << "reference.bin is incomplete" << endl;
        return 1;
    }
    Weights w("data/gpt2.bin");
    Model m(w);
    int n = m.vocabSize();
    bool ok = true;
    float worst = 0.0f;
    const float* s = nullptr;
    for (size_t p = 0; p < ids.size(); p++)
    {
        s = m.forward(ids[p], (int)p);
        for (int i = 0; i < n; i++)
        {
            float diff = fabs(s[i] - want[p * n + i]);
            if (!(diff <= worst))
            {
                worst = diff;
            }
        }
    }
    cout << "biggest score difference: " << worst << endl;
    if (!(worst < 0.05f))
    {
        cout << "FAILED: scores do not match" << endl;
        ok = false;
    }
    int pos = (int)ids.size();
    int same = 0;
    auto t0 = chrono::steady_clock::now();
    for (size_t i = 0; i < answer.size(); i++)
    {
        int next = best(s, n);
        cout << next << " ";
        if (next == answer[i])
        {
            same++;
        }
        s = m.forward(next, pos);
        pos++;
    }
    auto t1 = chrono::steady_clock::now();
    cout << endl;
    cout << "matching tokens: " << same << " of " << answer.size() << endl;
    if (same != (int)answer.size())
    {
        cout << "FAILED: tokens do not match" << endl;
        ok = false;
    }
    double sec = chrono::duration<double>(t1 - t0).count();
    cout << "speed: " << answer.size() / sec << " tokens per second" << endl;
    int last = (int)ids.size() - 1;
    s = m.forward(ids[last], last);
    if (best(s, n) != answer[0] || m.length() != (int)ids.size())
    {
        cout << "FAILED: going back to an earlier position" << endl;
        ok = false;
    }
    if (!rejects(m, -1, 0) || !rejects(m, n, 0) || !rejects(m, 0, 1024) || !rejects(m, 0, 500))
    {
        cout << "FAILED: bad input was accepted" << endl;
        ok = false;
    }
    cout << (ok ? "model tests passed" : "model tests FAILED") << endl;
    return ok ? 0 : 1;
}