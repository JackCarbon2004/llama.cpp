#pragma once

// LLAMA_MOE_CACHE_PREFETCH_INFLIGHT (llama-moe-cache.cpp): a cap on the experts queued on a prefetch stream. A demand
// upload submitted while a prefetch copy runs waits for the copy engine until the prefetch stream has nothing ready
// (results/llamacpp/live_budget_4090), so every expert queued ahead of a demand miss delays it by one copy.
//
// llama_moe_inflight_fifo: the prefetch uploads of one stream, oldest first, with the number of experts in each. The
// stream runs them in order, so the experts still queued are those of the batches after the newest completed one:
// pending() asks newest -> oldest, stops at the first completed batch, and drops it and every older one.

#include <algorithm>
#include <cstddef>
#include <deque>
#include <utility>

template <typename T>
struct llama_moe_inflight_fifo {
    struct entry {
        T      item;
        size_t n; // experts
    };
    std::deque<entry> q;

    void   push(T item, size_t n) { q.push_back({ std::move(item), n }); }
    void   clear() { q.clear(); }
    size_t size() const { return q.size(); }

    // done(item): true once the item's upload has completed (a failed query should also say true: it is not waited on)
    // n_queries (optional): incremented by the number of done() calls
    template <typename Done>
    size_t pending(Done && done, size_t * n_queries = nullptr) {
        size_t n  = 0;
        size_t i  = q.size();
        size_t nq = 0;
        while (i > 0) {
            nq++;
            if (done(q[i - 1].item)) {
                break; // it and everything older have completed
            }
            n += q[i - 1].n;
            i--;
        }
        q.erase(q.begin(), q.begin() + (std::ptrdiff_t) i);
        if (n_queries) {
            *n_queries += nq;
        }
        return n;
    }
};

// uploads one issue may add under the in-flight cap k (0: no cap) with `pending` experts queued, and the budget left
// (SIZE_MAX without one): min(budget_left, max(0, k - pending))
inline size_t llama_moe_inflight_cap(size_t budget_left, size_t k, size_t pending) {
    if (k == 0) {
        return budget_left;
    }
    return std::min(budget_left, k > pending ? k - pending : (size_t) 0);
}
