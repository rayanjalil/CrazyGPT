#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "ops.h"
using namespace std;
static bool ok = true;
static void near(float got, float want, const string& what)
{
    if (!(fabs(got - want) <= 1e-4f))
    {
        cout << "FAILED: " << what << " got " << got << " want " << want << endl;
        ok = false;
    }
}
static TensorInfo tensor(const vector<float>& v, uint32_t rows, uint32_t cols)
{
    TensorInfo t;
    t.data = v.data();
    t.rows = rows;
    t.cols = cols;
    return t;
}
int main()
{
    vector<float> a(19), b(19);
    for (int i = 0; i < 19; i++)
    {
        a[i] = (float)i;
        b[i] = 2.0f;
    }
    near(dot(a.data(), b.data(), 19), 342.0f, "dot");
    vector<float> y = {1, 2, 3};
    vector<float> x = {10, 20, 30};
    add(y.data(), x.data(), 3);
    near(y[0], 11.0f, "add 0");
    near(y[2], 33.0f, "add 2");
    vector<float> w = {1, 2, 3, 4, 5, 6};
    vector<float> bias = {0.5f, 0.5f, 0.5f};
    vector<float> in = {1, 2};
    vector<float> out(3);
    linear(in.data(), tensor(w, 2, 3), tensor(bias, 1, 3), out.data());
    near(out[0], 9.5f, "linear 0");
    near(out[1], 12.5f, "linear 1");
    near(out[2], 15.5f, "linear 2");
    vector<float> w5 = {1, 0, 0, 1, 1, 1, 2, 0, 0, 2};
    vector<float> b5 = {0, 0};
    vector<float> in5 = {1, 2, 3, 4, 5};
    vector<float> out5(2);
    linear(in5.data(), tensor(w5, 5, 2), tensor(b5, 1, 2), out5.data());
    near(out5[0], 12.0f, "linear 5 rows 0");
    near(out5[1], 15.0f, "linear 5 rows 1");
    vector<float> v = {1, 1, 1};
    vector<float> scores(2);
    matvec(tensor(w, 2, 3), v.data(), scores.data());
    near(scores[0], 6.0f, "matvec 0");
    near(scores[1], 15.0f, "matvec 1");
    vector<float> ln = {1, 2, 3, 4};
    vector<float> gamma = {1, 1, 1, 2};
    vector<float> beta = {0, 0, 0, 1};
    vector<float> lnOut(4);
    layerNorm(ln.data(), tensor(gamma, 1, 4), tensor(beta, 1, 4), lnOut.data());
    near(lnOut[0], -1.341635f, "layerNorm 0");
    near(lnOut[1], -0.447212f, "layerNorm 1");
    near(lnOut[3], 3.683271f, "layerNorm 3");
    vector<float> g = {-1, 0, 1, 2};
    gelu(g.data(), 4);
    near(g[0], -0.158808f, "gelu -1");
    near(g[1], 0.0f, "gelu 0");
    near(g[2], 0.841192f, "gelu 1");
    near(g[3], 1.954598f, "gelu 2");
    vector<float> s = {1, 2, 3};
    softmax(s.data(), 3);
    near(s[0], 0.090031f, "softmax 0");
    near(s[1], 0.244728f, "softmax 1");
    near(s[2], 0.665241f, "softmax 2");
    vector<float> big = {1000, 1000};
    softmax(big.data(), 2);
    near(big[0], 0.5f, "softmax with large numbers");
    vector<float> table((size_t)50257 * 768, 0.001f);
    vector<float> h(768, 1.0f);
    vector<float> logits(50257);
    auto t0 = chrono::steady_clock::now();
    matvec(tensor(table, 50257, 768), h.data(), logits.data());
    auto t1 = chrono::steady_clock::now();
    near(logits[50256], 0.768f, "full-size matvec");
    cout << "50257 x 768 matvec: " << chrono::duration<double, milli>(t1 - t0).count() << " ms" << endl;
    cout << (ok ? "ops tests passed" : "ops tests FAILED") << endl;
    return ok ? 0 : 1;
}