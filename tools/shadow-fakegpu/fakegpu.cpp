// A stand-in GPU for tests of the MoE cache, its prefetch transports and the live shadow on a machine without CUDA
// (llama_fakegpu_register, fakegpu.h). It registers a ggml backend named "CUDA" with one GPU device "CUDA0":
//   - its buffers are host memory that claims not to be (is_host = false), so llama.cpp treats tensors in them as device
//     tensors: weights offloaded with -ngl live there, --cpu-moe experts stay in host buffers, the MoE cache's banks and
//     the target's KV cache are "on the device";
//   - every backend made from it is a stream: asynchronous copies, event records and event waits are queued and run in
//     order by the stream's own thread; synchronize waits for the queue; a graph is computed by the CPU backend after
//     the stream's queue has drained, i.e. in stream order, like CUDA kernels behind the copies and waits queued before;
//   - events complete when the recording stream reaches them, and a wait captures the record it follows (CUDA's rule);
//   - the procs the engine asks the CUDA backend for by name exist: the event query, timing events and their elapsed
//     time (the 0020 clock), the blocking event, and set_n_threads.
// LLAMA_FAKEGPU_COPY_US=<n> sleeps n microseconds in every asynchronous host-to-device copy of at least
// LLAMA_FAKEGPU_COPY_MIN bytes (default 4096), so that copies are still in flight when the engine looks: without it
// the hand-overs between the compute thread and the prefetch pump would hardly ever be exercised.
//
// It proves orderings and bookkeeping (a run's logits must equal a run's without the cache), not speed.

#include "fakegpu.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace {

int64_t g_copy_us  = 0;
size_t  g_copy_min = 4096;

double now_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct fg_event {
    std::mutex              m;
    std::condition_variable cv;
    uint64_t recorded  = 0;
    uint64_t completed = 0;
    double   t_done_ms = 0.0; // completion time of the latest record
};

struct fg_op {
    enum kind_t { COPY_IN, COPY_OUT, RECORD, WAIT } kind;
    void *       dst = nullptr;
    const void * src = nullptr;
    size_t       n   = 0;
    std::vector<uint8_t> staged; // small copies are staged, as CUDA stages copies from pageable memory
    // shared: an event may be freed while a record or a wait of it is still queued, as CUDA allows (the engine frees a
    // prefetch batch's event right after queuing the wait on it)
    std::shared_ptr<fg_event> ev;
    uint64_t     gen = 0;
};

struct fg_stream {
    std::mutex              m;
    std::condition_variable cv, cv_idle;
    std::deque<fg_op>       q;
    bool busy = false, stop = false;
    std::thread    worker;
    ggml_backend_t cpu = nullptr;

    fg_stream() {
        cpu = ggml_backend_cpu_init();
        worker = std::thread([this]() { loop(); });
    }
    ~fg_stream() {
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_all();
        worker.join();
        ggml_backend_free(cpu);
    }
    void push(fg_op && op) {
        {
            std::lock_guard<std::mutex> lock(m);
            q.push_back(std::move(op));
        }
        cv.notify_one();
    }
    void sync() {
        std::unique_lock<std::mutex> lock(m);
        cv_idle.wait(lock, [&]() { return q.empty() && !busy; });
    }
    void loop() {
        for (;;) {
            fg_op op;
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [&]() { return stop || !q.empty(); });
                if (q.empty()) {
                    return;
                }
                op = std::move(q.front());
                q.pop_front();
                busy = true;
            }
            switch (op.kind) {
                case fg_op::COPY_IN:
                    if (g_copy_us > 0 && op.n >= g_copy_min) {
                        std::this_thread::sleep_for(std::chrono::microseconds(g_copy_us));
                    }
                    std::memcpy(op.dst, op.staged.empty() ? op.src : op.staged.data(), op.n);
                    break;
                case fg_op::COPY_OUT:
                    std::memcpy(op.dst, op.src, op.n);
                    break;
                case fg_op::RECORD: {
                    {
                        std::lock_guard<std::mutex> lock(op.ev->m);
                        op.ev->completed = std::max(op.ev->completed, op.gen);
                        op.ev->t_done_ms = now_ms();
                    }
                    op.ev->cv.notify_all();
                    break;
                }
                case fg_op::WAIT: {
                    std::unique_lock<std::mutex> lock(op.ev->m);
                    op.ev->cv.wait(lock, [&]() { return op.ev->completed >= op.gen; });
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> lock(m);
                busy = false;
                if (q.empty()) {
                    cv_idle.notify_all();
                }
            }
        }
    }
};

ggml_backend_reg_t fg_reg();

// ---- buffer ---------------------------------------------------------------------------------------------------------

void fg_buffer_free(ggml_backend_buffer_t buffer) {
    ::operator delete(buffer->context, std::align_val_t(128));
}
void * fg_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}
void fg_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset((char *) tensor->data + offset, value, size);
}
void fg_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy((char *) tensor->data + offset, data, size);
}
void fg_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, (const char *) tensor->data + offset, size);
}
bool fg_buffer_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor * src, ggml_tensor * dst) {
    // src in a host buffer or in a buffer of this device: both are plain memory here
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
void fg_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(buffer->context, value, buffer->size);
}

const ggml_backend_buffer_i fg_buffer_iface = {
    /* .free_buffer   = */ fg_buffer_free,
    /* .get_base      = */ fg_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ fg_buffer_memset_tensor,
    /* .set_tensor    = */ fg_buffer_set_tensor,
    /* .get_tensor    = */ fg_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ fg_buffer_cpy_tensor,
    /* .clear         = */ fg_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

const char * fg_buft_get_name(ggml_backend_buffer_type_t) {
    return "CUDA0";
}
ggml_backend_buffer_t fg_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    size = std::max<size_t>(size, 64);
    void * data = ::operator new((size + 127) / 128 * 128, std::align_val_t(128), std::nothrow);   // portable (MSVC too)
    if (data == nullptr) {
        return nullptr;
    }
    return ggml_backend_buffer_init(buft, fg_buffer_iface, data, size);
}
size_t fg_buft_get_alignment(ggml_backend_buffer_type_t) {
    return 128;
}
bool fg_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

ggml_backend_buffer_type_t fg_buffer_type();

// ---- backend (a stream) ---------------------------------------------------------------------------------------------

ggml_guid_t fg_guid() {
    static ggml_guid guid = { 0xfa, 0x4e, 0x67, 0x70, 0x75, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb };
    return &guid;
}

const char * fg_backend_get_name(ggml_backend_t) {
    return "CUDA";
}
void fg_backend_free(ggml_backend_t backend) {
    delete (fg_stream *) backend->context;
    delete backend;
}
void fg_backend_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    fg_op op;
    op.kind = fg_op::COPY_IN;
    op.dst  = (char *) tensor->data + offset;
    op.n    = size;
    if (size < g_copy_min) {
        op.staged.assign((const uint8_t *) data, (const uint8_t *) data + size);
    } else {
        op.src = data;
    }
    ((fg_stream *) backend->context)->push(std::move(op));
}
void fg_backend_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    fg_op op;
    op.kind = fg_op::COPY_OUT;
    op.dst  = data;
    op.src  = (const char *) tensor->data + offset;
    op.n    = size;
    ((fg_stream *) backend->context)->push(std::move(op));
}
void fg_backend_synchronize(ggml_backend_t backend) {
    ((fg_stream *) backend->context)->sync();
}
ggml_status fg_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    fg_stream * s = (fg_stream *) backend->context;
    s->sync(); // kernels run behind everything queued on the stream before them
    return ggml_backend_graph_compute(s->cpu, cgraph);
}
void fg_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    std::shared_ptr<fg_event> ev = *(std::shared_ptr<fg_event> *) event->context;
    fg_op op;
    op.kind = fg_op::RECORD;
    op.ev   = ev;
    {
        std::lock_guard<std::mutex> lock(ev->m);
        op.gen = ++ev->recorded;
    }
    ((fg_stream *) backend->context)->push(std::move(op));
}
void fg_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    std::shared_ptr<fg_event> ev = *(std::shared_ptr<fg_event> *) event->context;
    fg_op op;
    op.kind = fg_op::WAIT;
    op.ev   = ev;
    {
        std::lock_guard<std::mutex> lock(ev->m);
        op.gen = ev->recorded; // the record it follows; an event never recorded is not waited for
    }
    ((fg_stream *) backend->context)->push(std::move(op));
}

const ggml_backend_i fg_backend_iface = {
    /* .get_name            = */ fg_backend_get_name,
    /* .free                = */ fg_backend_free,
    /* .set_tensor_async    = */ fg_backend_set_tensor_async,
    /* .get_tensor_async    = */ fg_backend_get_tensor_async,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ fg_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ fg_backend_graph_compute,
    /* .event_record        = */ fg_backend_event_record,
    /* .event_wait          = */ fg_backend_event_wait,
    /* .graph_optimize      = */ nullptr,
};

// ---- device ---------------------------------------------------------------------------------------------------------

const char * fg_dev_get_name(ggml_backend_dev_t) {
    return "CUDA0";
}
const char * fg_dev_get_description(ggml_backend_dev_t) {
    return "fake GPU (CPU kernels behind emulated streams; tests only)";
}
void fg_dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = (size_t) 16 << 30;
    *total = (size_t) 16 << 30;
}
enum ggml_backend_dev_type fg_dev_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}
void fg_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = fg_dev_get_name(dev);
    props->description = fg_dev_get_description(dev);
    props->type        = fg_dev_get_type(dev);
    props->device_id   = nullptr;
    fg_dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
    };
}
ggml_backend_t fg_dev_init_backend(ggml_backend_dev_t dev, const char *) {
    return new ggml_backend {
        /* .guid    = */ fg_guid(),
        /* .iface   = */ fg_backend_iface,
        /* .device  = */ dev,
        /* .context = */ new fg_stream(),
    };
}
ggml_backend_buffer_type_t fg_dev_get_buffer_type(ggml_backend_dev_t) {
    return fg_buffer_type();
}
bool fg_dev_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true; // the CPU kernels, on this device's buffers
}
bool fg_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == fg_buffer_type(); // like CUDA: host buffers are not readable in place
}
bool fg_dev_offload_op(ggml_backend_dev_t, const ggml_tensor *) {
    return false;
}
ggml_backend_event_t fg_dev_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ new std::shared_ptr<fg_event>(std::make_shared<fg_event>()),
    };
}
void fg_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t event) {
    delete (std::shared_ptr<fg_event> *) event->context;
    delete event;
}
void fg_dev_event_synchronize(ggml_backend_dev_t, ggml_backend_event_t event) {
    fg_event * ev = ((std::shared_ptr<fg_event> *) event->context)->get();
    std::unique_lock<std::mutex> lock(ev->m);
    const uint64_t gen = ev->recorded;
    ev->cv.wait(lock, [&]() { return ev->completed >= gen; });
}

const ggml_backend_device_i fg_device_iface = {
    /* .get_name             = */ fg_dev_get_name,
    /* .get_description      = */ fg_dev_get_description,
    /* .get_memory           = */ fg_dev_get_memory,
    /* .get_type             = */ fg_dev_get_type,
    /* .get_props            = */ fg_dev_get_props,
    /* .init_backend         = */ fg_dev_init_backend,
    /* .get_buffer_type      = */ fg_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ fg_dev_supports_op,
    /* .supports_buft        = */ fg_dev_supports_buft,
    /* .offload_op           = */ fg_dev_offload_op,
    /* .event_new            = */ fg_dev_event_new,
    /* .event_free           = */ fg_dev_event_free,
    /* .event_synchronize    = */ fg_dev_event_synchronize,
};

ggml_backend_dev_t fg_device() {
    static ggml_backend_device dev = {
        /* .iface   = */ fg_device_iface,
        /* .reg     = */ fg_reg(),
        /* .context = */ nullptr,
    };
    return &dev;
}

ggml_backend_buffer_type_t fg_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ fg_buft_get_name,
            /* .alloc_buffer     = */ fg_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ fg_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ fg_buft_is_host,
        },
        /* .device  = */ fg_device(),
        /* .context = */ nullptr,
    };
    return &buft;
}

// ---- reg and the procs asked for by name ---------------------------------------------------------------------------

void fg_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_cpu_set_n_threads(((fg_stream *) backend->context)->cpu, n_threads);
}
int fg_event_query(ggml_backend_event_t event) {
    if (!event) {
        return -1;
    }
    fg_event * ev = ((std::shared_ptr<fg_event> *) event->context)->get();
    std::lock_guard<std::mutex> lock(ev->m);
    return ev->completed >= ev->recorded ? 1 : 0;
}
bool fg_event_elapsed_ms(ggml_backend_event_t start, ggml_backend_event_t end, float * ms) {
    fg_event * a = ((std::shared_ptr<fg_event> *) start->context)->get();
    fg_event * b = ((std::shared_ptr<fg_event> *) end->context)->get();
    double ta, tb;
    {
        std::lock_guard<std::mutex> lock(a->m);
        if (a->recorded == 0 || a->completed < a->recorded) {
            return false;
        }
        ta = a->t_done_ms;
    }
    {
        std::lock_guard<std::mutex> lock(b->m);
        if (b->recorded == 0 || b->completed < b->recorded) {
            return false;
        }
        tb = b->t_done_ms;
    }
    *ms = (float) (tb - ta);
    return true;
}

const char * fg_reg_get_name(ggml_backend_reg_t) {
    return "CUDA";
}
size_t fg_reg_get_device_count(ggml_backend_reg_t) {
    return 1;
}
ggml_backend_dev_t fg_reg_get_device(ggml_backend_reg_t, size_t) {
    return fg_device();
}
void * fg_reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return (void *) fg_set_n_threads;
    }
    if (std::strcmp(name, "ggml_backend_cuda_event_query") == 0) {
        return (void *) fg_event_query;
    }
    if (std::strcmp(name, "ggml_backend_cuda_event_new_timing") == 0 || std::strcmp(name, "ggml_backend_cuda_event_new_blocking") == 0) {
        return (void *) fg_dev_event_new;
    }
    if (std::strcmp(name, "ggml_backend_cuda_event_elapsed_ms") == 0) {
        return (void *) fg_event_elapsed_ms;
    }
    return nullptr;
}

ggml_backend_reg_t fg_reg() {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ {
            /* .get_name         = */ fg_reg_get_name,
            /* .get_device_count = */ fg_reg_get_device_count,
            /* .get_device       = */ fg_reg_get_device,
            /* .get_proc_address = */ fg_reg_get_proc_address,
        },
        /* .context = */ nullptr,
    };
    return &reg;
}

} // namespace

bool llama_fakegpu_register() {
    static bool done = false;
    const char * v = std::getenv("LLAMA_FAKEGPU");
    if (!(v && *v && std::atoi(v) != 0)) {
        return false;
    }
    if (done) {
        return true;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            std::fprintf(stderr, "llama_fakegpu: a real GPU backend is present; LLAMA_FAKEGPU ignored\n");
            return false;
        }
    }
    if (const char * us = std::getenv("LLAMA_FAKEGPU_COPY_US"); us && *us) {
        g_copy_us = std::max(0, std::atoi(us));
    }
    if (const char * mn = std::getenv("LLAMA_FAKEGPU_COPY_MIN"); mn && *mn) {
        g_copy_min = (size_t) std::max(1, std::atoi(mn));
    }
    ggml_backend_register(fg_reg());
    done = true;
    std::fprintf(stderr, "llama_fakegpu: registered a fake GPU as CUDA0 (tests only: CPU kernels behind emulated streams; copy delay %lld us for copies >= %zu bytes)\n",
            (long long) g_copy_us, g_copy_min);
    return true;
}
