// Whether the software card still sees what it is there to see: each kernel here has one fault of a kind that
// a real card lets pass or answers with wrong numbers, and one has none.
//     check LIBCUDA
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace {
void* library;
template<typename F> F function(const char* name) {
    void* at = dlsym(library, name);
    if (!at) { fprintf(stderr, "the card has no %s\n", name); exit(2); }
    return (F)at;
}
const char* source = R"cuda(
// Adds the numbers of a block in three steps: over the warp, over shared memory, over the block's threads.
extern "C" __global__ void right(const int* in, int* out, int n) {
    __shared__ int sums[2];
    int own = 0;
    for (int i = blockIdx.x * n + threadIdx.x; i < (blockIdx.x + 1) * n; i += blockDim.x) own += in[i];
    for (int by = 16; by; by /= 2) own += __shfl_xor_sync(~0u, own, by);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = own;
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = sums[0] + sums[1];
}
extern "C" __global__ void two_bars(const int* in, int* out, int n) {
    if (threadIdx.x < 32) asm volatile("bar.sync 1, 32;" ::: "memory"); else asm volatile("bar.sync 2, 32;" ::: "memory");
    out[threadIdx.x] = 32;
}
extern "C" __global__ void one_bar_alone(const int* in, int* out, int n) {
    if (threadIdx.x < 32) asm volatile("bar.sync 1, 64;" ::: "memory"); else asm volatile("bar.sync 2, 64;" ::: "memory");
    out[threadIdx.x] = 1;
}
extern "C" __global__ void past_the_end(const int* in, int* out, int n) { out[blockIdx.x * n + threadIdx.x + 1] = 1; }
extern "C" __global__ void read_past_the_end(const int* in, int* out, int n) { out[blockIdx.x * n + threadIdx.x] = in[blockIdx.x * n + threadIdx.x + 4 * 128]; }
extern "C" __global__ void far_away(const int* in, int* out, int n) { out[(1 << 26) + threadIdx.x] = 1; }
extern "C" __global__ void below(const int* in, int* out, int n) { if (threadIdx.x == 0) out[-1] = 1; }
extern "C" __global__ void askew(const int* in, int* out, int n) { *(int2*)(out + 2 * threadIdx.x % 32 + 1) = make_int2(n, n); }
extern "C" __global__ void past_an_array(const int* in, int* out, int n) {
    __shared__ int row[32], next[32];
    row[threadIdx.x] = next[threadIdx.x & 31] = 1;
    __syncthreads();
    out[threadIdx.x] = row[threadIdx.x & 31] + next[threadIdx.x & 31];
}
__device__ void put(int* row, int at) { row[at] = 1; }
extern "C" __global__ void past_by_pointer(const int* in, int* out, int n) {
    __shared__ int row[32], next[32];
    put(row, threadIdx.x); put(next, threadIdx.x & 31);
    __syncthreads();
    out[threadIdx.x] = row[threadIdx.x & 31] + next[threadIdx.x & 31];
}
extern "C" __global__ void wide_shift(const int* in, int* out, int n) { out[threadIdx.x] = 1u << (threadIdx.x + 1); }
extern "C" __global__ void by_nothing(const int* in, int* out, int n) { out[threadIdx.x] = n / (int)(threadIdx.x / 32); }
// The first warp writes its sum where the others may not have read the value before it.
extern "C" __global__ void used_again(const int* in, int* out, int n) {
    __shared__ int room; const int t = threadIdx.x;
    if (t == 0) room = 7;
    __syncthreads();
    const int seen = room, next = __shfl_sync(0xffffffffu, seen, 0) + 1;
    if (t == 0) room = next;
    __syncthreads();
    out[t] = seen;
}
// The threads read what their neighbours write, and nobody waits.
extern "C" __global__ void no_barrier(const int* in, int* out, int n) {
    __shared__ int row[64];
    row[threadIdx.x] = in[threadIdx.x];
    out[threadIdx.x] = row[63 - threadIdx.x];
}
extern "C" __global__ void unwritten(const int* in, int* out, int n) {
    __shared__ int row[64];
    if (threadIdx.x) row[threadIdx.x] = 0;
    __syncthreads();
    out[threadIdx.x] = row[threadIdx.x];
}
extern "C" __global__ void one_stays_away(const int* in, int* out, int n) {
    if (threadIdx.x != 5) __syncthreads();
    out[threadIdx.x] = 0;
}
// Two warps that each wait at a place of their own are right.
extern "C" __global__ void crews(const int* in, int* out, int n) {
    __shared__ int row[64];
    if (threadIdx.x < 32) { row[threadIdx.x] = in[threadIdx.x]; __syncthreads(); }
    else __syncthreads();
    if (threadIdx.x >= 32) out[threadIdx.x - 32] = row[threadIdx.x - 32];
}
extern "C" __global__ void parted(const int* in, int* out, int n) {
    if (threadIdx.x & 1) __syncthreads();
    else __syncthreads();
    out[threadIdx.x] = 0;
}
)cuda";
// Two builds of one source, whose shared arrays differ in size.
const char* sized = R"cuda(
template<class T> __device__ void turned(const T* in, T* out) {
    __shared__ T row[ROWS], next[ROWS];
    row[threadIdx.x % ROWS] = in[threadIdx.x % ROWS];
    next[threadIdx.x % ROWS] = 0;
    __syncthreads();
    out[threadIdx.x] = row[ROWS - 1 - threadIdx.x % ROWS] + next[threadIdx.x % ROWS];
}
extern "C" __global__ void turn(const int* in, int* out, int n) { turned(in, out); }
)cuda";
// An instruction that cards have since compute capability 6.1, in a template that only newer cards are given.
const char* later = R"cuda(
template<bool NEW> __device__ int dot(int a, int b) {
    int sum = 0;
    if constexpr (NEW) asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(a), "r"(b), "r"(0));
    return sum;
}
extern "C" __global__ void dots(const int* in, int* out, int n) { out[threadIdx.x] = dot<WITH>(in[0], in[1]); }
)cuda";
bool compiles(const char* text, std::vector<const char*> options) {
    void* program;
    function<int (*)(void**, const char*, const char*, int, void*, void*)>("nvrtcCreateProgram")(&program, text, "check.cu", 0, nullptr, nullptr);
    return !function<int (*)(void*, int, const char**)>("nvrtcCompileProgram")(program, (int)options.size(), options.data());
}
void* compiled(const char* text, std::vector<const char*> options) {
    void *program, *module;
    options.push_back("--gpu-architecture=sm_86");
    function<int (*)(void**, const char*, const char*, int, void*, void*)>("nvrtcCreateProgram")(&program, text, "check.cu", 0, nullptr, nullptr);
    if (function<int (*)(void*, int, const char**)>("nvrtcCompileProgram")(program, (int)options.size(), options.data())) {
        size_t n = 0; function<int (*)(void*, size_t*)>("nvrtcGetProgramLogSize")(program, &n);
        char* log = (char*)calloc(n + 1, 1); function<int (*)(void*, char*)>("nvrtcGetProgramLog")(program, log);
        fprintf(stderr, "the kernels do not compile:\n%s\n", log); exit(2);
    }
    size_t size = 0; function<int (*)(void*, size_t*)>("nvrtcGetPTXSize")(program, &size);
    char* code = (char*)malloc(size); function<int (*)(void*, char*)>("nvrtcGetPTX")(program, code);
    if (function<int (*)(void**, const void*)>("cuModuleLoadData")(&module, code)) exit(2);
    return module;
}
int wrong = 0;
void say(bool good, const char* what) { printf("%s: %s\n", good ? "seen" : "NOT SEEN", what); wrong += !good; }
}

int main(int, char** args) {
    library = dlopen(args[1], RTLD_NOW);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    void *context;
    function<int (*)(unsigned)>("cuInit")(0);
    function<int (*)(void**, int)>("cuDevicePrimaryCtxRetain")(&context, 0);
    uint64_t early; const bool refused = function<int (*)(uint64_t*, size_t)>("cuMemAlloc_v2")(&early, 4) == 201;
    function<int (*)(void*)>("cuCtxSetCurrent")(context);
    say(refused, "an allocation on a thread that has not bound the card");
    auto pin = function<int (*)(void*, size_t, unsigned)>("cuMemHostRegister_v2"); auto unpin = function<int (*)(void*)>("cuMemHostUnregister");
    say(!pin(&early, 8, 0) && pin(&early, 8, 0) == 712 && !unpin(&early) && unpin(&early) == 713, "memory of the host pinned or given back twice");
    say(compiles(later, {"-DWITH=true", "--gpu-architecture=sm_61"}) && compiles(later, {"-DWITH=false", "--gpu-architecture=sm_60"}) &&
        !compiles(later, {"-DWITH=true", "--gpu-architecture=sm_60"}), "an instruction that this kind of card does not have");
    void* module = compiled(source, {});
    uint64_t in, out;
    auto alloc = function<int (*)(uint64_t*, size_t)>("cuMemAlloc_v2");
    alloc(&in, 512 * sizeof(int)); alloc(&out, 64 * sizeof(int));
    int numbers[512], got[64];
    for (int i = 0; i < 512; i++) numbers[i] = i;
    function<int (*)(uint64_t, const void*, size_t)>("cuMemcpyHtoD_v2")(in, numbers, sizeof numbers);
    auto run = [&](const char* name, unsigned blocks, int n, unsigned rows = 1) {
        void* kernel; if (function<int (*)(void**, void*, const char*)>("cuModuleGetFunction")(&kernel, module, name)) { fprintf(stderr, "no kernel %s\n", name); exit(2); }
        void* arguments[] = {&in, &out, &n};
        int code = function<int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**)>("cuLaunchKernel")(kernel, blocks, rows, 1, 64, 1, 1, 0, nullptr, arguments, nullptr);
        const int later = function<int (*)(void*, uint64_t, size_t)>("cuMemcpyDtoH_v2")(got, out, sizeof got); if (!code) code = later; // what goes wrong in a kernel is said by the call that waits for it
        return code;
    };
    auto shared = [&](const char* name, unsigned bytes, int given) {
        void* kernel; int n = 64; void* arguments[] = {&in, &out, &n};
        if (function<int (*)(void**, void*, const char*)>("cuModuleGetFunction")(&kernel, module, name)) exit(2);
        if (given && function<int (*)(void*, int, int)>("cuFuncSetAttribute")(kernel, 8, given)) return 1;
        return function<int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**)>("cuLaunchKernel")(kernel, 1, 1, 1, 64, 1, 1, bytes, nullptr, arguments, nullptr);
    };
    bool good = run("right", 4, 128) == 0;
    for (int b = 0; b < 4; b++) { int sum = 0; for (int i = 0; i < 128; i++) sum += numbers[b * 128 + i]; good &= got[b] == sum; }
    say(good, "a kernel without a fault gives the right numbers");
    good = run("crews", 1, 64) == 0; for (int i = 0; i < 32; i++) good &= got[i] == numbers[i];
    say(good, "warps that wait at places of their own go on together");
    void* const first = module;
    module = compiled(sized, {"-DROWS=2"}); good = run("turn", 1, 64) == 0 && got[0] == numbers[1];
    module = compiled(sized, {"-DROWS=64"}); good &= run("turn", 1, 64) == 0;
    for (int i = 0; i < 64; i++) good &= got[i] == numbers[63 - i];
    say(good, "two builds of one source have shared arrays of their own"); module = first;
    say(run("crews", 1, 64, 65535) == 0 && run("crews", 1, 64, 65536) != 0, "a grid with more rows of blocks than a card takes");
    say(shared("crews", 48 << 10, 0) == 0 && shared("crews", (48 << 10) + 1, 0) != 0 && shared("crews", 64 << 10, 64 << 10) == 0 && shared("crews", 64 << 10, 200 << 10) != 0,
        "more shared memory for a block than it was given");
    say(run("two_bars", 1, 64) == 0 && got[0] == 32 && run("one_bar_alone", 1, 64) != 0, "a barrier that lets go at the arrivals of another");
    say(run("past_the_end", 1, 64) != 0, "a write one element past the end");
    say(run("read_past_the_end", 1, 64) != 0, "a read past the end");
    say(run("far_away", 1, 64) != 0, "a write far outside of every allocation");
    say(run("below", 1, 64) != 0, "a write before the start");
    say(run("askew", 1, 64) != 0, "a pair of numbers at an address that is no multiple of its size");
    say(run("past_an_array", 1, 64) != 0, "an index past the end of an array in shared memory");
    say(run("past_by_pointer", 1, 64) != 0, "a write past an array in shared memory through a pointer");
    say(run("wide_shift", 1, 64) != 0, "a shift by more bits than the number has");
    say(run("by_nothing", 1, 64) != 0, "a division by zero");
    say(run("one_stays_away", 1, 64) != 0, "a thread that leaves the others waiting");
    say(run("parted", 1, 64) != 0, "threads that wait at different barriers");
    // These two give wrong numbers, in one of two launches at the latest, which run the threads in opposite order.
    bool differs = false;
    for (int k = 0; k < 2; k++) { run("no_barrier", 1, 64); for (int i = 0; i < 64; i++) differs |= got[i] != numbers[63 - i]; }
    say(differs, "a value read before a neighbour has written it");
    differs = false;
    for (int k = 0; k < 4; k++) { run("used_again", 1, 64); for (int i = 0; i < 64; i++) differs |= got[i] != 7; }
    say(differs, "a shared place that one warp writes again while another has still to read it");
    run("unwritten", 1, 64);
    say(got[0] != 0, "a value read that nobody has written");
    uint64_t kept; alloc(&kept, 64);
    function<void (*)(long, long)>("softcard_refuse")(1, 1);
    uint64_t a, b, c;
    say(alloc(&a, 64) == 0 && alloc(&b, 64) != 0 && alloc(&c, 64) == 0, "an allocation that is to be refused");
    // What waits for nothing comes as late as the calls allow.
    void *beside, *mark, *again; int *host, sums[3];
    function<int (*)(void**, unsigned)>("cuStreamCreate")(&beside, 1);
    function<int (*)(void**, unsigned)>("cuEventCreate")(&mark, 0); function<int (*)(void**, unsigned)>("cuEventCreate")(&again, 0);
    function<int (*)(void**, size_t)>("cuMemAllocHost_v2")((void**)&host, sizeof numbers);
    auto record = function<int (*)(void*, void*)>("cuEventRecord"); auto wait = function<int (*)(void*, void*, unsigned)>("cuStreamWaitEvent");
    auto settle = function<int (*)(void*)>("cuStreamSynchronize");
    auto fill = [&](int with) { for (int i = 0; i < 512; i++) host[i] = with; function<int (*)(uint64_t, const void*, size_t, void*)>("cuMemcpyHtoDAsync_v2")(in, host, sizeof numbers, beside); };
    auto zero = [&] { settle(beside); int none[512] = {}; function<int (*)(uint64_t, const void*, size_t)>("cuMemcpyHtoD_v2")(in, none, sizeof none); };
    module = first; auto total = [&] { run("right", 4, 128); return got[0]; };
    zero(); fill(1); sums[0] = total();
    zero(); fill(1); record(mark, beside); wait(nullptr, mark, 0); sums[1] = total();
    say(sums[0] == 0 && sums[1] == 128, "a kernel that does not wait for a copy on another stream");
    zero(); fill(1); record(mark, beside); wait(nullptr, mark, 0); settle(beside); fill(2); record(mark, beside); sums[2] = total();
    say(sums[2] == 128, "a wait is for the mark that was set before it");
    auto launched = [&](bool follows) { // a copy that is done before the kernel whose input it overwrites
        void* kernel; int n = 128; void* arguments[] = {&in, &out, &n}; function<int (*)(void**, void*, const char*)>("cuModuleGetFunction")(&kernel, module, "right");
        zero(); function<int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**)>("cuLaunchKernel")(kernel, 4, 1, 1, 64, 1, 1, 0, nullptr, arguments, nullptr);
        if (follows) { record(again, nullptr); wait(beside, again, 0); }
        fill(1); settle(beside); function<int (*)(void*, uint64_t, size_t)>("cuMemcpyDtoH_v2")(got, out, sizeof got); return got[0];
    };
    say(launched(false) == 128 && launched(true) == 0, "a copy on another stream that overwrites what a kernel still reads");
    fill(3); auto back = function<int (*)(void*)>("cuMemFreeHost");
    say(back(host) != 0 && settle(beside) == 0 && back(host) == 0, "memory of the host that is given back before the copy from it is done");
    return wrong != 0;
}
