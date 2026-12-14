#include <iostream>
#include <string>
#include "hashmap.h"
using namespace std;

int main() {
    bool ok = true;
    HashMap<string, int> m;
    for (int i = 0; i < 100000; i++) m.put("key" + to_string(i), i);
    if (m.size() != 100000) ok = false;
    for (int i = 0; i < 100000; i++) {
        int* v = m.get("key" + to_string(i));
        if (!v || *v != i) ok = false;
    }
    m.put("key5", 999);
    if (*m.get("key5") != 999 || m.size() != 100000) ok = false;
    if (!m.erase("key7") || m.has("key7") || m.size() != 99999) ok = false;
    if (m.erase("key7")) ok = false;
    if (m.get("nothing") != nullptr) ok = false;

    size_t seen = 0;
    m.forEach([&](const string&, int) { seen++; });
    if (seen != 99999) ok = false;

    HashMap<int, int> c;
    c.put(50256, 1);
    c.put(50256, 2);
    if (*c.get(50256) != 2 || c.size() != 1) ok = false;
    for (int i = 0; i < 50257; i++) c.put(i, i * 2);
    for (int i = 0; i < 50257; i++) {
        if (*c.get(i) != i * 2) ok = false;
    }

    cout << (ok ? "hashmap tests passed" : "hashmap tests FAILED") << endl;
    return ok ? 0 : 1;
}