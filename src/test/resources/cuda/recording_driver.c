// A recording CUDA context for decode call traces. Device addresses are
// opaque numbers and function handles are their names. The child JVM owns this library.
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int scenario(const char *name) {
    const char *selected = getenv("SCALLAMA_TEST_CUDA_FAILURE");
    return selected && strcmp(selected, name) == 0;
}

// The full-model probe checks for this symbol before opening a backend.
// Flush each record before the JVM can write the next step boundary.
int recordingDriver(void) { return 1; }

static void record(const char *what, size_t bytes) {
    if (!scenario("decode")) abort();
    printf("%s %zu\n", what, bytes);
    fflush(stdout);
}

static void mark(const char *what) {
    if (scenario("decode")) {
        puts(what);
        fflush(stdout);
    }
}

__attribute__((destructor)) static void unloaded(void) {
    if (scenario("constructor")) {
        puts("driver library unloaded");
        fflush(stdout);
    }
}

int cuInit(unsigned flags) { return 0; }
int cuDeviceGetCount(int *out) { *out = 1; return 0; }
int cuDeviceGet(int *out, int index) {
    if ((scenario("constructor") || scenario("lookup")) && index == 9) return 101;
    if (scenario("lookup") && index == 1) return 4;
    *out = (scenario("constructor") || scenario("identity") || scenario("singleton") || scenario("interleave")) ? index : 0;
    return 0;
}
int cuDeviceGetName(char *out, int len, int device) {
    if (scenario("constructor") && device == 1) return 1;
    snprintf(out, len, "recording driver");
    return 0;
}
int cuDevicePrimaryCtxRetain(void **out, int device) { *out = (void *)(uintptr_t)(device + 1); return 0; }
static _Thread_local void *current_context;
int cuCtxSetCurrent(void *ctx) { current_context = ctx; return 0; }
int cuCtxGetCurrent(void **out) { *out = current_context; return 0; }
int cuCtxSynchronize(void) { mark("wait context"); return 0; }
int cuDevicePrimaryCtxRelease_v2(int device) {
    if (scenario("constructor")) printf("release context %d\n", device);
    return 0;
}
int cuDeviceGetAttribute(int *out, int id, int device) {
#ifdef RECORD_PRODUCTS
    if (id == 75 || id == 76) { *out = id == 75 ? 7 : 5; return 0; }
#endif
    if (id == 18 && scenario("integrated")) { *out = 1; return 0; }
    *out = id == 75 ? 8 : id == 76 ? 6 : id == 16 ? 48 : id == 39 ? 1536 : id == 97 ? 101376 : 0;
    return 0;
}
int cuDeviceGetUuid_v2(void *out, int device) {
    if (!scenario("singleton") && !getenv("RECORDING_UUID")) return 1;
    memset(out, 0x53, 16);
    memcpy(out, &device, sizeof(device));
    return 0;
}
int cuDriverGetVersion(int *out) { *out = scenario("old-driver") ? 11080 : 12000; return 0; }
int cuMemGetInfo_v2(size_t *free, size_t *total) {
    if (scenario("allocation")) return 1;
    *free = *total = 8ULL << 30;
    if (scenario("pinning")) *free = 32ULL << 20;
    return 0;
}
int cuMemAlloc_v2(uint64_t *out, size_t bytes) {
    if (scenario("allocation")) return 2;
    if (scenario("interleave")) printf("allocate in context %" PRIuPTR "\n", (uintptr_t)current_context);
    if (scenario("decode")) record("alloc", bytes);
    static uint64_t next = 4096;
    *out = next;
    next += (bytes + 255) & ~(size_t)255;
    return 0;
}
int cuMemFree_v2(uint64_t ptr) { mark("free"); return 0; }
int cuMemsetD32_v2(uint64_t dst, unsigned value, size_t words) {
    if (scenario("decode")) record("zero", words * 4);
    return 0;
}
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, size_t bytes) {
    printf("upload %zu\n", bytes);
    fflush(stdout);
    return 0;
}

int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t bytes, void *stream) {
    record("upload-async", bytes);
    return 0;
}

int cuMemcpyDtoD_v2(uint64_t dst, uint64_t src, size_t bytes) {
    record("copy", bytes);
    return 0;
}

int cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t bytes, void *stream) {
    record("copy-async", bytes);
    return 0;
}

static size_t env_size(const char *name, size_t fallback) {
    const char *raw = getenv(name);
    return raw && *raw ? (size_t)strtoull(raw, NULL, 10) : fallback;
}

int cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t bytes) {
    if (scenario("bounds")) return 0;
    record("download", bytes);
    // Return logits picking token 3, or uniform router weights when enabled; fail on unknown readbacks.
    size_t vocab = env_size("RECORDING_VOCAB", 17);
    if (vocab > 3 && bytes == vocab * sizeof(float)) {
        memset(dst, 0, bytes);
        ((float *)dst)[3] = 1.0f;
        return 0;
    }
    // A top-1 rehearsal returns the winning index and its score for each row.
    if (bytes > 0 && bytes <= env_size("RECORDING_TOP_ROWS", 0) * 2 * sizeof(int) && bytes % (2 * sizeof(int)) == 0) {
        for (size_t i = 0; i < bytes / sizeof(int); i += 2) {
            ((int *)dst)[i] = 3;
            ((float *)dst)[i + 1] = 1.0f;
        }
        return 0;
    }
    size_t used = env_size("RECORDING_ROUTER_IDS", 0);
    if (used > 0 && bytes > 0 && bytes % (used * sizeof(float)) == 0) {
        float *w = (float *)dst;
        for (size_t i = 0; i < bytes / sizeof(float); ++i) w[i] = 1.0f / (float)used;
        return 0;
    }
    return 1;
}

static size_t router_singles;
int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t bytes, void *stream) {
    record("download-async", bytes);
    size_t experts = env_size("RECORDING_ROUTER_EXPERTS", 0);
    size_t used = env_size("RECORDING_ROUTER_IDS", 0);
    if (used > 0 && experts >= used && bytes > 0 && bytes % (used * (sizeof(float) + sizeof(int))) == 0) {
        size_t rows = bytes / (used * (sizeof(float) + sizeof(int)));
        size_t count = rows * used;
        size_t base = rows == 1 ? ((router_singles++ / 4) * used) % experts : 0;
        float *w = (float *)dst;
        int *ids = (int *)(w + count);
        for (size_t i = 0; i < count; ++i) w[i] = 1.0f / (float)used;
        for (size_t r = 0; r < rows; ++r)
            for (size_t k = 0; k < used; ++k)
                ids[r * used + k] = (int)((base + r * used + k) % experts);
        return 0;
    }
    if (used == 0 && experts >= 2 && bytes > 0 && bytes % (experts * sizeof(float)) == 0) {
        size_t rows = bytes / (experts * sizeof(float));
        size_t base = rows == 1 ? ((router_singles++ / 4) * 2) % experts : 0;
        memset(dst, 0, bytes);
        float *s = (float *)dst;
        for (size_t r = 0; r < rows; ++r) {
            s[r * experts + (base + 2 * r) % experts] = 2.0f;
            s[r * experts + (base + 2 * r + 1) % experts] = 1.0f;
        }
        return 0;
    }
    return 1;
}

// No copies are queued. The first sync reports an injected error, then both destroys
// succeed. Any later use of either handle reports an invalid handle.
static _Thread_local int stream_live, event_live, sync_count;
static uintptr_t next_stream = 1, next_event = 1;
int cuStreamCreate(void **out, unsigned flags) {
    if (scenario("decode")) { *out = (void *)next_stream++; mark("stream create"); return 0; }
    if (!scenario("stream")) abort();
    *out = &stream_live;
    stream_live = 1;
    sync_count = 0;
    return 0;
}
int cuEventCreate(void **out, unsigned flags) {
    if (scenario("decode")) { *out = (void *)next_event++; mark("event create"); return 0; }
    if (!scenario("stream")) abort();
    *out = &event_live;
    event_live = 1;
    return 0;
}
int cuStreamSynchronize(void *stream) {
    if (scenario("decode")) { mark("wait stream"); return 0; }
    if (!scenario("stream")) abort();
    puts("sync stream");
    if (!stream_live) return 400;
    return sync_count++ == 0 ? 1 : 0;
}
int cuEventDestroy_v2(void *event) {
    if (scenario("decode")) { mark("event destroy"); return 0; }
    if (!scenario("stream")) abort();
    puts("destroy event");
    if (!event_live) return 400;
    event_live = 0;
    return 0;
}
int cuStreamDestroy_v2(void *stream) {
    if (scenario("decode")) { mark("stream destroy"); return 0; }
    if (!scenario("stream")) abort();
    puts("destroy stream");
    if (!stream_live) return 400;
    stream_live = 0;
    return 0;
}
int cuEventRecord(void *event, void *stream) {
    if (!scenario("decode")) abort();
    mark(stream ? "event record stream" : "event record");
    return 0;
}
int cuStreamWaitEvent(void *stream, void *event, unsigned flags) {
    if (!scenario("decode")) abort();
    mark(stream ? "stream wait" : "default wait");
    return 0;
}
int cuEventSynchronize(void *event) {
    if (!scenario("decode")) abort();
    mark("wait event");
    return 0;
}

int cuGetErrorName(int code, const char **out) {
    switch (code) {
        case 1: *out = "CUDA_ERROR_INVALID_VALUE"; break;
        case 2: *out = "CUDA_ERROR_OUT_OF_MEMORY"; break;
        case 4: *out = "CUDA_ERROR_DEINITIALIZED"; break;
        case 101: *out = "CUDA_ERROR_INVALID_DEVICE"; break;
        case 400: *out = "CUDA_ERROR_INVALID_HANDLE"; break;
        default: return 1;
    }
    return 0;
}
int cuModuleLoadData(void **out, const void *image) { *out = (void *)1; return 0; }
int cuModuleUnload(void *module) { return 0; }
int cuModuleGetFunction(const char **out, void *module, const char *name) { *out = name; return 0; }
#ifdef COUNT_PARAMS
int cuFuncGetParamCount(const char *fn, size_t *count) {
    *count = 3;
    puts("count parameters");
    return 0;
}
#endif
int cuFuncGetAttribute(int *out, int attr, const char *fn) {
    switch (attr) {
        case 0: *out = 1024; break; // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        case 4: *out = strcmp(fn, "register_heavy") == 0 ? 128 : 32; break; // CU_FUNC_ATTRIBUTE_NUM_REGS
        default: return 1;
    }
    return 0;
}
int cuFuncSetAttribute(void *fn, int attr, int value) { return 0; }
int cuOccupancyMaxActiveBlocksPerMultiprocessor(int *out, void *fn, int threads, size_t shared) { *out = 4; return 0; }

typedef struct { const char *fn; unsigned x, y, z, bx, by, bz, shared; } Launch;
typedef struct { Launch launch; void **args; } KernelParams; // prefix of CUDA_KERNEL_NODE_PARAMS_v2
typedef struct { Launch launch; uint64_t args[17]; } Node;
typedef struct { size_t count; Node nodes[2048]; } Graph; // Foresight.Capacity

static size_t paged_args(const char *fn) {
    if (strcmp(fn, "prepare_qkv_f16") == 0) return 17;
    if (strcmp(fn, "attend_batch_paged_rows_d128") == 0) return 15;
    if (strcmp(fn, "prepare_queries_paged_rows") == 0) return 9;
    if (strcmp(fn, "store_kv_paged_rows") == 0) return 12;
    return 0;
}

// Both launch paths marshal each argument into an eight-byte slot. Copy the
// values when installed because the next node reuses the parameter workspace.
static Node snapshot(Launch launch, void **args) {
    Node node = { .launch = launch };
    for (size_t i = 0; i < paged_args(launch.fn); ++i)
        memcpy(&node.args[i], args[i], sizeof(node.args[i]));
    return node;
}

static void print_node(const Node *node) {
    Launch p = node->launch;
    printf("args %s %u %u %u %u %u %u %u", p.fn, p.x, p.y, p.z, p.bx, p.by, p.bz, p.shared);
    for (size_t i = 0; i < paged_args(p.fn); ++i) printf(" %" PRIx64, node->args[i]);
    putchar('\n');
}

static void grid(const char *kind, Launch p) {
    printf("%s %s %ux%ux%u\n", kind, p.fn, p.x, p.y, p.z);
}

int cuLaunchKernel(const char *fn, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by,
                   unsigned bz, unsigned shared, void *stream, void **args, void **extra) {
    if (strcmp(fn, "matmul_q8_0_i8_n1") == 0) printf("row warps %d\n", *(const int *)args[16]);
    if (scenario("decode")) grid("launch", (Launch){fn, x, y, z, bx, by, bz, shared});
    else printf("launch %s\n", fn);
    if (getenv("RECORDING_PAGED_ARGS")) {
        Node node = snapshot((Launch){fn, x, y, z, bx, by, bz, shared}, args);
        print_node(&node);
    }
    fflush(stdout);
    return 0;
}
int cuGraphCreate(Graph **out, unsigned flags) {
    mark("graph");
    *out = calloc(1, sizeof(Graph));
    return *out ? 0 : 2;
}
int cuGraphAddKernelNode_v2(Node **out, Graph *graph, void **deps, size_t n, const KernelParams *params) {
    if (graph->count == sizeof(graph->nodes) / sizeof(Node)) abort();
    Node *node = &graph->nodes[graph->count++];
    *node = snapshot(params->launch, params->args);
    *out = node;
    if (scenario("decode")) grid("node", node->launch);
    else printf("node %s\n", node->launch.fn);
    fflush(stdout);
    return 0;
}
int cuGraphInstantiateWithFlags(void **out, void *graph, uint64_t flags) { mark("instantiate"); *out = graph; return 0; }
int cuGraphLaunch(Graph *graph, void *stream) {
    puts("replay");
    if (scenario("decode"))
        for (size_t i = 0; i < graph->count; ++i) grid("replayed", graph->nodes[i].launch);
    if (getenv("RECORDING_PAGED_ARGS"))
        for (size_t i = 0; i < graph->count; ++i) print_node(&graph->nodes[i]);
    fflush(stdout);
    return 0;
}
int cuGraphExecKernelNodeSetParams_v2(Graph *graph, Node *node, const KernelParams *params) {
    *node = snapshot(params->launch, params->args);
    if (scenario("decode")) {
        grid("update", node->launch);
        fflush(stdout);
    }
    return 0;
}
int cuGraphExecDestroy(void *exec) { return 0; }
int cuGraphDestroy(void *graph) { free(graph); return 0; }

#ifndef COMPILER
#define COMPILER 12000
#endif
int nvrtcVersion(int *major, int *minor) { *major = COMPILER / 1000; *minor = (COMPILER % 1000) / 10; return 0; }
int nvrtcCreateProgram(void **out, const char *src, const char *name, int count, void *headers, void *names) {
    *out = (void *)1;
    return 0;
}
int nvrtcCompileProgram(void *prog, int count, const char **options) {
    if (scenario("compiler-headers")) {
        for (int i = 0; i < count; ++i)
            if (strncmp(options[i], "--include-path=", 15) == 0) puts(options[i]);
    }
    if (scenario("kept-image")) puts("compile program");
    return 0;
}
int nvrtcGetPTXSize(void *prog, size_t *bytes) { *bytes = 4; return 0; }
int nvrtcGetPTX(void *prog, char *out) { memcpy(out, "ptx", 4); return 0; }
int nvrtcDestroyProgram(void **prog) { return 0; }

// The bindings resolve these symbols at startup. This pass must never call them.
#define UNUSED(name) int name(void) { fprintf(stderr, "unexpected %s\n", #name); abort(); }
int cuMemAllocHost_v2(void **out, size_t bytes) {
    if (!scenario("decode")) abort();
    record("alloc-host", bytes);
    *out = calloc(1, bytes ? bytes : 1);
    return *out ? 0 : 2;
}
int cuMemFreeHost(void *ptr) {
    if (!scenario("decode")) abort();
    mark("free-host");
    free(ptr);
    return 0;
}
int cuMemHostRegister_v2(void *pages, size_t bytes, unsigned flags) {
    if (!scenario("pinning")) abort();
    return 0;
}
int cuMemHostUnregister(void *pages) {
    if (!scenario("pinning")) abort();
    return 0;
}
UNUSED(nvrtcGetProgramLogSize)
UNUSED(nvrtcGetProgramLog)

// Singleton tests switch the NVML clock reason while the same backend serves steps.
int nvmlInit_v2(void) { return 0; }
int nvmlShutdown(void) { return 0; }
int nvmlDeviceGetHandleByPciBusId_v2(const char *bus, void **out) { *out = (void *)1; return 0; }
int nvmlDeviceGetCurrentClocksEventReasons(void *device, uint64_t *out) {
    const char *path = getenv("RECORDING_THERMAL_FLAG");
    FILE *hot = path ? fopen(path, "r") : NULL;
    *out = hot ? 0x20 : 0;
    if (hot) fclose(hot);
    return 0;
}

// On a target without the fused batch kernel, record the two products around softmax.
#ifdef RECORD_PRODUCTS
int cublasCreate_v2(void **out) { *out = (void *)1; return 0; }
int cublasGetVersion_v2(void *handle, int *out) { *out = 12000; return 0; }
int cublasSetWorkspace_v2(void *handle, uint64_t at, size_t bytes) { return 0; }
int cublasDestroy_v2(void *handle) { return 0; }
int cublasGemmEx(void *handle, int ta, int tb, int m, int n, int k, const float *scale,
                 uint64_t a, int at, int lda, uint64_t b, int bt, int ldb, const float *beta,
                 uint64_t c, int ct, int ldc, int compute, int algo) { return 0; }
int cublasGemmBatchedEx(void *handle, int ta, int tb, int m, int n, int k, const float *scale,
                        uint64_t a, int at, int lda, uint64_t b, int bt, int ldb, const float *beta,
                        uint64_t c, int ct, int ldc, int count, int compute, int algo) {
    printf("gemm %d %d %d %d %d %d\n", m, n, k, ldb, ldc, count);
    fflush(stdout);
    return 0;
}
#endif
