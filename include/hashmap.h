#pragma once
#include <cstddef>
#include <string>
using namespace std;
inline size_t hashOf(const string& s) 
{
    size_t h = 1469598103934665603ULL;
    for (unsigned char c : s) 
    {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}
inline size_t hashOf(int x) 
{
    size_t h = (size_t)x * 11400714819323198485ULL;
    return h;
}
template <typename K, typename V>
class HashMap 
{
    struct Node 
    {
        K key;
        V value;
        Node* next;
    };
    Node** table;
    size_t cap;
    size_t count;
    size_t slot(const K& k, size_t c) const 
    {
        size_t h = hashOf(k);
        h ^= h >> 32;
        return h & (c - 1);
    }
    void grow() 
    {
        size_t newCap = cap * 2;
        Node** nt = new Node*[newCap]();
        for (size_t i = 0; i < cap; i++) 
        {
            Node* n = table[i];
            while (n) 
            {
                Node* next = n->next;
                size_t s = slot(n->key, newCap);
                n->next = nt[s];
                nt[s] = n;
                n = next;
            }
        }
        delete[] table;
        table = nt;
        cap = newCap;
    }
public:
    HashMap(size_t initial = 16) : count(0) 
    {
        cap = 16;
        while (cap < initial) 
        {
            cap <<= 1;
        }
        table = new Node*[cap]();
    }
    ~HashMap() 
    {
        clear();
        delete[] table;
    }
    HashMap(const HashMap&) = delete;
    HashMap& operator=(const HashMap&) = delete;
    void clear() 
    {
        for (size_t i = 0; i < cap; i++) 
        {
            Node* n = table[i];
            while (n) 
            {
                Node* next = n->next;
                delete n;
                n = next;
            }
            table[i] = nullptr;
        }
        count = 0;
    }
    void put(const K& key, const V& value) 
    {
        size_t s = slot(key, cap);
        for (Node* n = table[s]; n; n = n->next) 
        {
            if (n->key == key) 
            {
                n->value = value;
                return;
            }
        }
        if ((count + 1) * 4 > cap * 3) 
        {
            grow();
            s = slot(key, cap);
        }
        table[s] = new Node{key, value, table[s]};
        count++;
    }
    V* get(const K& key) const 
    {
        for (Node* n = table[slot(key, cap)]; n; n = n->next) 
        {
            if (n->key == key) 
            {
                return &n->value;
            }
        }
        return nullptr;
    }
    bool has(const K& key) const 
    { 
        return get(key) != nullptr; 
    }
    bool erase(const K& key) 
    {
        size_t s = slot(key, cap);
        Node* prev = nullptr;
        for (Node* n = table[s]; n; prev = n, n = n->next) 
        {
            if (n->key == key) 
            {
                if (prev) 
                {
                    prev->next = n->next;
                }
                else 
                {
                    table[s] = n->next;
                }
                delete n;
                count--;
                return true;
            }
        }
        return false;
    }
    size_t size() const 
    { 
        return count; 
    }
    template <typename F>
    void forEach(F f) const 
    {
        for (size_t i = 0; i < cap; i++) 
        {
            for (Node* n = table[i]; n; n = n->next) 
            {
                f(n->key, n->value);
            }
        }
    }
};