// A graphics card made of the processor, for tests: the CUDA driver, compiler and cuBLAS functions
// that scallama binds. Kernels are compiled for the processor (compile.sh) and every thread of a
// block runs, as a fiber, from one point of synchronization to the next.
//
// It is strict where a card is silent. These are errors, with the kernel and the line:
//  - an access outside an allocation (guard pages; what lies between the end and the page is checked),
//  - threads of a warp or block that wait at different places, or for a thread that has ended,
//  - a copy that leaves its allocation.
// These give garbage every time, where a card gives it now and then:
//  - device and shared memory that nothing has written (0x7f bytes: NaN or a huge number),
//  - shared memory read before `cp.async` was waited for,
//  - a result that depends on the order of threads or blocks (every second one runs backwards, and
//    in every second pair a warp goes ahead of the others as far as it can),
//  - work that should have waited for other work: each queue (the card's own and every stream) does what
//    it is given as late as the calls allow. A copy on a stream of its own that nothing waits for arrives
//    after the kernel that reads it, and one that waits for nothing overwrites what a kernel still reads.
//    Which calls wait for what: https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html
#include <dlfcn.h>
#include <algorithm>
#include <setjmp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "include/device.h"
#undef threadIdx
#undef blockIdx
#undef blockDim
#undef gridDim
#undef __shared__
#undef __global__

namespace {
using soft::Slot;
enum Error { OK = 0, INVALID = 1, NO_MEMORY = 2, NO_CONTEXT = 201, NOT_FOUND = 500, ILLEGAL_ADDRESS = 700, ALREADY_REGISTERED = 712, NOT_REGISTERED = 713, LAUNCH_FAILED = 719 };
constexpr int Garbage = 0x7f, MaxThreads = 1024, Stack = 256 * 1024, Rings = 4;
constexpr size_t Page = 4096;

long number(const char* name, long otherwise) { const char* v = getenv(name); return v && *v ? atol(v) : otherwise; }
int complain(int code, const char* format, ...) {
    va_list list; va_start(list, format);
    fputs("softcard: ", stderr); vfprintf(stderr, format, list); fputc('\n', stderr); fflush(stderr);
    va_end(list); return code;
}

// ---- memory
struct Block { size_t bytes; char* map; size_t mapped; long long id; };
std::recursive_mutex lock;
std::map<uint64_t, Block> blocks;
std::map<uint64_t, size_t> gone; // the last ones given back, for what is said of a stray access
size_t used = 0;
long long ids = 0;
size_t smaller = 0; // what a test makes of the card's memory; 0 leaves it as it is
size_t total() { static const size_t all = (size_t)number("SOFTCARD_MIB", 8192) << 20; return smaller ? smaller : all; }
size_t room() { return total() > used ? total() - used : 0; }
long played = 0; int ofHost = 0; // the generation and whether the card is part of the host, where a test chose them
long refuseAfter = 0, refusals = 0; // so many allocations are still made, then so many are refused
int retained = 0; // how often the card's context is held
thread_local void* current = nullptr; // the context that a thread has bound: without one, a card refuses what it is asked
std::map<void*, size_t> pinned; // memory of the host that was taken for copies
std::map<const char*, const char*> registered; // memory of the host that the card may read by itself
#define BOUND if (!current) return NO_CONTEXT
bool refused() { if (!refusals) return false; if (refuseAfter > 0) { refuseAfter--; return false; } refusals--; return true; }
std::atomic<long> held{0}; // host blocks, streams, events and modules that nobody has given back
size_t paged(size_t n) { return (n + Page - 1) & ~(Page - 1); }

const std::pair<const uint64_t, Block>* find(uint64_t at) {
    auto it = blocks.upper_bound(at);
    if (it == blocks.begin()) return nullptr;
    --it; return at < it->first + it->second.bytes ? &*it : nullptr;
}
bool holds(uint64_t at, size_t bytes, const char* what) {
    if (bytes == 0) return true;
    const auto* b = find(at);
    if (b && at + bytes <= b->first + b->second.bytes) return true;
    if (b) complain(0, "%s of %zu bytes at offset %zu of an allocation of %zu bytes", what, bytes, (size_t)(at - b->first), b->second.bytes);
    else complain(0, "%s of %zu bytes at an address that is not allocated", what, bytes);
    return false;
}
// An allocation ends within a grain of a page that nobody may touch, so a read past its end fails too. What its pages
// have besides it keeps its garbage: whoever changes that wrote past the end, or before the start.
constexpr size_t Grain = 256; // what a card aligns an allocation to at least
size_t aside(size_t bytes) { return paged(bytes) - ((bytes + Grain - 1) & ~(Grain - 1)); }
struct Rest { char *front, *back; size_t before, after; };
Rest rest(uint64_t base, const Block& b) { return {b.map + Page, (char*)base + b.bytes, aside(b.bytes), paged(b.bytes) - aside(b.bytes) - b.bytes}; }
bool intact(uint64_t base, const Block& b) {
    static const std::vector<char> unwritten(Page, (char)Garbage);
    const Rest r = rest(base, b);
    if (!memcmp(r.back, unwritten.data(), r.after) && !memcmp(r.front, unwritten.data(), r.before)) return true;
    for (size_t k = 0; k < r.after; k++) if (r.back[k] != (char)Garbage) { complain(0, "a write %zu bytes past the end of an allocation of %zu bytes", k, b.bytes); return false; }
    for (size_t k = r.before; k-- > 0;) if (r.front[k] != (char)Garbage) { complain(0, "a write %zu bytes before the start of an allocation of %zu bytes", r.before - k, b.bytes); return false; }
    return true;
}

// ---- threads
enum State { Ready, AtWarp, AtBlock, AtBar, Done };
struct Copy { char* to; const char* from; int bytes, real, group; };
struct Fiber {
    soft::Thread self; State state; int line, value, threads, barrier; unsigned mask; const Slot* got;
    jmp_buf at; bool begun; char* stack; std::vector<Copy> copies; int groups;
};
struct Warp { Slot in[32]; Slot out[Rings][32]; int ring; };
struct Module { void* library; const soft::Kernel* kernels; soft::Thread** self; const soft::Runtime** runtime; bool bounded; };
// A block has 48 KiB of shared memory unless the function is given more (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK).
struct Function { const Module* module; const soft::Kernel* kernel; size_t sharing = 48 * 1024; };

Fiber fibers[MaxThreads];
Warp warps[MaxThreads / 32 + 1];
ucontext_t entry;
jmp_buf scheduler;
sigjmp_buf broken;
Fiber* running = nullptr;
int count = 0, sum = 0, failure = 0;
const Function* function = nullptr;
void** arguments = nullptr;
struct Shared { size_t bytes; const char* name; };
std::map<char*, Shared> sharedHere; // the shared variables that this block has made garbage, each with its fences
std::atomic<long> worker{0};
struct sigaction before[3];

[[noreturn]] void fail(const char* what, int line) {
    failure = LAUNCH_FAILED;
    complain(0, "%s, line %d, block (%u, %u, %u), thread %u: %s", function->kernel->name, line, running->self.block.x, running->self.block.y, running->self.block.z, running->self.thread.x, what);
    siglongjmp(broken, 1);
}
void pause(State state, int line) {
    Fiber* me = running; me->state = state; me->line = line;
    if (_setjmp(me->at) == 0) _longjmp(scheduler, 1);
}
const Slot* warp(unsigned mask, const void* value, size_t bytes, int line) {
    Fiber* me = running;
    if (!(mask >> me->self.lane & 1)) fail("a thread waits for a mask that leaves it out", line);
    Slot& s = warps[me->self.thread.x / 32].in[me->self.lane];
    if (bytes) memcpy(s.bytes, value, bytes);
    me->mask = mask; pause(AtWarp, line); return me->got;
}
int block(int add, int line) { running->value = add; Fiber* me = running; pause(AtBlock, line); return me->value; }
void bar(int barrier, int threads, int line) { running->threads = threads; running->barrier = barrier; pause(AtBar, line); }
void shared(void* at, size_t bytes, const char* name) { if (sharedHere.emplace((char*)at, Shared{bytes, name}).second) memset(at, Garbage, bytes); }
// After a block: nobody has written on a fence.
void fences(const char* dynamic, size_t bytes) {
    static const std::string whole(sizeof(soft::Fence), (char)Garbage);
    const auto broken = [](const char* at) { return memcmp(at, whole.data(), whole.size()) != 0; };
    running = &fibers[0];
    for (const auto& [at, s] : sharedHere)
        if (broken(at) || broken(at + s.bytes - whole.size())) fail((std::string("a write outside of the shared array ") + s.name).c_str(), 0);
    if (dynamic && broken(dynamic + bytes)) fail("a write past the shared memory that the launch gives", 0);
}
void copy(void* to, const void* from, int bytes, int real) {
    memset(to, Garbage, bytes); // nobody may read it before the wait
    running->copies.push_back({(char*)to, (const char*)from, bytes, real, running->groups});
}
void commit() { running->groups++; }
void await(int pending) {
    auto& c = running->copies; size_t kept = 0;
    for (auto& one : c)
        if (one.group < running->groups - pending) { memcpy(one.to, one.from, one.real); memset(one.to + one.real, 0, one.bytes - one.real); }
        else c[kept++] = one;
    c.resize(kept);
}
const soft::Runtime runtime = {warp, block, bar, shared, copy, commit, await, fail};

void body() {
    for (;;) {
        function->kernel->run(arguments);
        running->state = Done;
        if (_setjmp(running->at) == 0) _longjmp(scheduler, 1);
    }
}
void resume(Fiber& f) {
    running = &f; *function->module->self = &f.self;
    if (_setjmp(scheduler)) return;
    if (f.begun) _longjmp(f.at, 1);
    f.begun = true;
    getcontext(&entry); entry.uc_stack.ss_sp = f.stack; entry.uc_stack.ss_size = Stack; entry.uc_link = nullptr;
    makecontext(&entry, body, 0); setcontext(&entry);
}
// Lets the warp's threads go on whose partners have all come to the same line.
bool releaseWarp(int w) {
    Fiber* f = fibers + w * 32; const int n = count - w * 32 < 32 ? count - w * 32 : 32; bool any = false;
    for (int i = 0; i < n; i++) {
        if (f[i].state != AtWarp) continue;
        const unsigned mask = f[i].mask & (n < 32 ? (1u << n) - 1 : ~0u); bool all = true;
        for (int j = 0; j < n && all; j++) if (mask >> j & 1) all = f[j].state == AtWarp && f[j].line == f[i].line && f[j].mask == f[i].mask;
        if (!all) continue;
        Warp& p = warps[w]; Slot* out = p.out[p.ring = (p.ring + 1) % Rings];
        for (int j = 0; j < 32; j++) if ((out[j].there = mask >> j & 1)) memcpy(out[j].bytes, p.in[j].bytes, sizeof out[j].bytes);
        for (int j = 0; j < n; j++) if (mask >> j & 1) { f[j].state = Ready; f[j].got = out; }
        any = true;
    }
    return any;
}
[[noreturn]] void stuck() {
    std::string places;
    for (int i = 0; i < count; i++) {
        static const char* const names[] = {"ready", "in its warp", "in the block", "at a barrier", "ended"};
        const bool same = i > 0 && fibers[i].state == fibers[i - 1].state && fibers[i].line == fibers[i - 1].line;
        if (!same && places.size() < 400) places += " thread " + std::to_string(i) + " waits " + names[fibers[i].state] + (fibers[i].state == Done ? "" : " at line " + std::to_string(fibers[i].line)) + ";";
    }
    running = &fibers[0]; fail(("its threads wait for each other:" + places).c_str(), fibers[0].line);
}
void runBlock(unsigned order) {
    const bool backwards = order & 1, ahead = order & 2;
    sharedHere.clear();
    for (int i = 0; i < count; i++) { fibers[i].state = Ready; fibers[i].copies.clear(); fibers[i].groups = 0; }
    const int warpCount = (count + 31) / 32;
    for (;;) {
        int done = 0, waiting = 0; sum = 0; bool one = true;
        // Threads that all go to the next point of waiting read what they share before one of them writes there again. A warp
        // that is ahead of the others, up to where it has to wait for them, does not leave them that time.
        for (int k = 0; k < count; k++) {
            const int i = backwards ? count - 1 - k : k, w = i / 32;
            if (fibers[i].state == Ready) resume(fibers[i]);
            const bool last = k == count - 1 || (backwards ? i - 1 : i + 1) / 32 != w;
            if (ahead && last) while (releaseWarp(w)) for (int j = w * 32; j < count && j / 32 == w; j++) if (fibers[j].state == Ready) resume(fibers[j]);
        }
        for (int i = 0; i < count; i++) {
            const Fiber& f = fibers[i]; done += f.state == Done;
            // Warps may come to a barrier at different places (q8_crew.cuh does), the threads of a warp may not.
            if (f.state == AtBlock) { waiting++; sum += f.value; one &= i % 32 == 0 || fibers[i - 1].line == f.line; }
        }
        if (done == count) return;
        if (waiting == count) {
            if (!one) stuck();
            for (int i = 0; i < count; i++) { fibers[i].state = Ready; fibers[i].value = sum; }
            continue;
        }
        bool any = false;
        for (int w = 0; w < warpCount; w++) any |= releaseWarp(w);
        for (int i = 0; i < count && !any; i++) if (fibers[i].state == AtBar) {
            const auto with = [&](const Fiber& f) { return f.state == AtBar && f.barrier == fibers[i].barrier; };
            int there = 0; for (int j = 0; j < count; j++) there += with(fibers[j]);
            if (there < fibers[i].threads) continue;
            for (int j = count - 1; j >= 0; j--) if (j != i && with(fibers[j])) fibers[j].state = Ready;
            fibers[i].state = Ready; any = true;
        }
        if (!any) stuck();
    }
}
void onSignal(int signal, siginfo_t* info, void* context) {
    if (worker.load() == syscall(SYS_gettid) && running) {
        failure = ILLEGAL_ADDRESS;
        const uint64_t at = (uint64_t)info->si_addr; auto it = blocks.upper_bound(at); std::string where = "address " + std::to_string(at) + ", which is not allocated";
        for (const auto& [from, block] : gone) if (at - from < block) where += "; it was in an allocation of " + std::to_string(block) + " bytes that has been given back";
        if (it != blocks.begin()) { --it; if (at - it->first < it->second.bytes + (1 << 20)) where = std::to_string(at - it->first - it->second.bytes) + " bytes past the end of an allocation of " + std::to_string(it->second.bytes) + " bytes"; }
        complain(0, "%s, block (%u, %u, %u), thread %u, after line %d: %s", function->kernel->name, running->self.block.x, running->self.block.y, running->self.block.z, running->self.thread.x, running->line,
                 signal == SIGFPE ? "a division by zero" : ("access to " + where).c_str());
        siglongjmp(broken, 1);
    }
    const struct sigaction& old = before[signal == SIGSEGV ? 0 : signal == SIGBUS ? 1 : 2];
    if (old.sa_flags & SA_SIGINFO) old.sa_sigaction(signal, info, context);
    else if (old.sa_handler != SIG_DFL && old.sa_handler != SIG_IGN) old.sa_handler(signal);
    else { sigaction(signal, &old, nullptr); raise(signal); }
}
// Where the time went, by kernel, printed when the process ends if SOFTCARD_TALLY is set.
struct Tally {
    struct Row { long launches = 0, blocks = 0; double seconds = 0, checks = 0; };
    std::map<std::string, Row> rows;
    ~Tally() {
        if (!number("SOFTCARD_TALLY", 0)) return;
        std::vector<std::pair<std::string, Row>> all(rows.begin(), rows.end());
        std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.second.seconds > b.second.seconds; });
        for (auto& [name, r] : all) fprintf(stderr, "softcard: %8.2f s (%.2f s of checks), %7ld launches, %9ld blocks: %s\n", r.seconds + r.checks, r.checks, r.launches, r.blocks, name.c_str());
    }
};
Tally& tally() { static Tally all; return all; }
double clocked() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
// The allocations that the arguments of a launch point into: what it can have written past the end of.
template<typename Each> void touched(const Function* f, void** args, Each each) {
    for (int i = 0; i < f->kernel->count; i++) for (size_t at = 0; at + 8 <= (size_t)f->kernel->sizes[i]; at += 8) {
        uint64_t word; memcpy(&word, (char*)args[i] + at, 8); if (const auto* b = find(word)) each(b->first, b->second);
    }
}
void leaveWord(); // leaves a file beside the library, by which the workflow knows that tests ran here and did not all skip
struct Launch { const Function* function; unsigned x, y, z, bx, by, bz, shared; };
int refusal(const Launch& l) {
    const size_t threads = (size_t)l.bx * l.by * l.bz;
    const char* name = l.function->kernel->name;
    if (!threads || threads > MaxThreads || l.by != 1 || l.bz != 1) return complain(INVALID, "%s with blocks of %u x %u x %u threads", name, l.bx, l.by, l.bz);
    if (!l.x || !l.y || !l.z) return complain(INVALID, "%s with a grid of %u x %u x %u blocks", name, l.x, l.y, l.z);
    // What a card says of itself (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y and _Z); the first of the three goes to 2^31 - 1.
    if (l.x > 0x7fffffffu || l.y > 65535 || l.z > 65535) return complain(INVALID, "%s with a grid of %u x %u x %u blocks", name, l.x, l.y, l.z);
    if (l.shared > l.function->sharing) return complain(INVALID, "%s with %u bytes of shared memory", name, l.shared);
    return OK;
}
int launch(const Launch& l, void** args) {
    std::lock_guard<std::recursive_mutex> guard(lock);
    static long launches = 0; static const bool log = number("SOFTCARD_LOG", 0) != 0;
    const size_t threads = (size_t)l.bx * l.by * l.bz;
    const char* name = l.function->kernel->name;
    if (log) complain(0, "launch %s %ux%ux%u of %u", name, l.x, l.y, l.z, l.bx);
    leaveWord();
    const double began = clocked();
    function = l.function; arguments = args; count = (int)threads; failure = OK;
    *function->module->runtime = &runtime;
    void* dynamic = l.shared ? dlsym(function->module->library, "soft_room") : nullptr;
    for (int i = 0; i < count; i++) {
        Fiber& f = fibers[i];
        if (!f.stack) f.stack = (char*)mmap(nullptr, Stack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        f.self.thread = {(unsigned)i, 0, 0}; f.self.lane = i % 32; f.self.blocks = {l.bx, l.by, l.bz}; f.self.grid = {l.x, l.y, l.z}; f.line = 0;
    }
    struct sigaction mine; memset(&mine, 0, sizeof mine);
    mine.sa_sigaction = onSignal; mine.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER; sigemptyset(&mine.sa_mask);
    worker = syscall(SYS_gettid);
    const int signals[] = {SIGSEGV, SIGBUS, SIGFPE};
    for (int i = 0; i < 3; i++) sigaction(signals[i], &mine, &before[i]);
    const size_t grid = (size_t)l.x * l.y * l.z; const bool turned = launches++ & 1;
    if (sigsetjmp(broken, 1) == 0)
        for (size_t k = 0; k < grid; k++) {
            const size_t b = turned ? grid - 1 - k : k;
            if (dynamic) memset(dynamic, Garbage, l.shared + sizeof(soft::Fence));
            for (int i = 0; i < count; i++) fibers[i].self.block = {(unsigned)(b % l.x), (unsigned)(b / l.x % l.y), (unsigned)(b / l.x / l.y)};
            runBlock((unsigned)(b + launches));
            fences((const char*)dynamic, l.shared);
        }
    else for (Fiber& f : fibers) f.begun = false; // their stacks are left where they were
    running = nullptr; worker = 0;
    for (int i = 0; i < 3; i++) sigaction(signals[i], &before[i], nullptr);
    const double ran = clocked();
    auto check = [&](uint64_t base, const Block& b) { if (!intact(base, b)) { complain(0, "found after %s", name); const Rest r = rest(base, b); memset(r.back, Garbage, r.after); memset(r.front, Garbage, r.before); failure = ILLEGAL_ADDRESS; } };
    if (!failure) { if (launches % 64) touched(l.function, args, check); else for (const auto& [base, b] : blocks) check(base, b); }
    auto& row = tally().rows[name]; row.launches++; row.blocks += grid; row.seconds += ran - began; row.checks += clocked() - ran;
    return failure;
}

// ---- queues
struct Work { std::function<int()> act; const char *from, *to; }; // and the memory of the host that it reads or writes
struct Queue { std::deque<Work> waiting; long given = 0, done = 0; };
struct Event { std::shared_ptr<Queue> of; long upto = 0; };
const std::shared_ptr<Queue> own = std::make_shared<Queue>();
std::vector<std::shared_ptr<Queue>> others;
int broke = OK; // what went wrong in work whose giver has long returned: the next call that waits says it
constexpr size_t MostWaiting = 4096;
void reach(Queue& q, long upto) {
    while (q.done < upto) { Work next = std::move(q.waiting.front()); q.waiting.pop_front(); q.done++; if (const int rc = next.act()) if (!broke) broke = rc; }
}
int told() { const int rc = broke; broke = OK; return rc; }
int finish(Queue& q) { reach(q, q.given); return told(); }
int finishAll() {
    static bool turned = false; turned = !turned; // two queues that do not wait for each other: now the one, now the other goes first
    if (turned) reach(*own, own->given);
    for (const auto& q : others) reach(*q, q->given);
    return finish(*own);
}
// No stream and the one that CUDA calls the legacy stream are the card's own queue.
std::shared_ptr<Queue> queue(void* stream) { return (uintptr_t)stream < 2 ? own : *(std::shared_ptr<Queue>*)stream; }
int give(void* stream, std::function<int()> act, const void* host = nullptr, size_t bytes = 0) {
    Queue& q = *queue(stream); q.waiting.push_back({std::move(act), (const char*)host, (const char*)host + bytes}); q.given++;
    if (q.waiting.size() > MostWaiting) reach(q, q.given - (long)MostWaiting / 2);
    return OK;
}
bool awaited(const void* at, size_t bytes) { // whether work that is still to be done uses this memory of the host
    const char *from = (const char*)at, *to = from + bytes; auto uses = [&](const Queue& q) { for (const Work& w : q.waiting) if (w.from < to && from < w.to) return true; return false; };
    if (uses(*own)) return true;
    for (const auto& q : others) if (uses(*q)) return true;
    return false;
}
using Values = std::vector<std::vector<char>>;
Values taken(const Function* f, void** args) { Values all; for (int i = 0; i < f->kernel->count; i++) all.emplace_back((char*)args[i], (char*)args[i] + f->kernel->sizes[i]); return all; }
int launchLater(void* stream, const Launch& l, std::shared_ptr<Values> values) {
    if (const int rc = refusal(l)) return rc;
    return give(stream, [l, values] { std::vector<void*> args; for (auto& v : *values) args.push_back(v.data()); return launch(l, args.data()); });
}
}

#define API extern "C" __attribute__((visibility("default")))
#define GUARD std::lock_guard<std::recursive_mutex> guard(lock)

// ---- the device
API int cuInit(unsigned) { return OK; }
API int cuDriverGetVersion(int* out) { *out = 12080; return OK; }
API int cuDeviceGetCount(int* out) { *out = 1; return OK; }
API int cuDeviceGet(int* out, int index) { *out = 0; return index == 0 ? OK : 101; }
API int cuDeviceGetName(char* out, int n, int) { snprintf(out, n, "softcard"); return OK; }
long arch() { static const long asked = number("SOFTCARD_ARCH", 86); return played ? played : asked; }
// Cards before sm_80 hold fewer threads at a time and have less shared memory.
bool older() { return arch() < 80; }
int mostShared() { return older() ? 65536 : 101376; }
// What was compiled or measured for one kind of card is not found again on another.
API int cuDeviceGetUuid_v2(void* out, int) { memset(out, 0x5c, 16); ((char*)out)[0] = (char)arch(); ((char*)out)[1] = (char)ofHost; return OK; }
API int cuDeviceGetUuid(void* out, int) { return cuDeviceGetUuid_v2(out, 0); }
API int cuDeviceGetAttribute(int* out, int id, int) {
    *out = id == 75 ? arch() / 10 : id == 76 ? arch() % 10 : id == 18 ? ofHost : id == 16 ? 4 : id == 39 ? (older() ? 1024 : 1536) : id == 97 ? mostShared() : 0;
    return OK;
}
API int cuDevicePrimaryCtxRetain(void** out, int) { GUARD; retained++; *out = (void*)1; return OK; }
API int cuDevicePrimaryCtxRelease_v2(int) { GUARD; if (!retained) return NO_CONTEXT; retained--; return OK; }
API int cuDevicePrimaryCtxGetState(int, unsigned* flags, int* active) { GUARD; *flags = 0; *active = retained > 0; return OK; }
API int cuCtxSetCurrent(void* to) { current = to; return OK; }
API int cuCtxGetCurrent(void** out) { *out = current; return OK; }
API int cuCtxSynchronize() { BOUND; GUARD; return finishAll(); }
API int cuGetErrorName(int code, const char** out) {
    *out = code == INVALID ? "CUDA_ERROR_INVALID_VALUE" : code == NO_MEMORY ? "CUDA_ERROR_OUT_OF_MEMORY" : code == 101 ? "CUDA_ERROR_INVALID_DEVICE" :
           code == NOT_FOUND ? "CUDA_ERROR_NOT_FOUND" : code == NO_CONTEXT ? "CUDA_ERROR_INVALID_CONTEXT" :
           code == ALREADY_REGISTERED ? "CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED" : code == NOT_REGISTERED ? "CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED" : code == ILLEGAL_ADDRESS ? "CUDA_ERROR_ILLEGAL_ADDRESS" : "CUDA_ERROR_LAUNCH_FAILED";
    return OK;
}

// ---- memory
// A card that is part of the host calls free only what nothing holds: here half, and the files that the host keeps in memory are the other.
API int cuMemGetInfo_v2(size_t* free, size_t* all) { BOUND; GUARD; *all = total(); *free = ofHost ? room() / 2 : room(); return OK; }
API int cuMemAlloc_v2(uint64_t* out, size_t bytes) {
    BOUND;
    GUARD;
    if (!bytes) return INVALID;
    const size_t inside = paged(bytes);
    if (inside > room() || refused()) return NO_MEMORY;
    char* map = (char*)mmap(nullptr, inside + 2 * Page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) return NO_MEMORY;
    mprotect(map, Page, PROT_NONE); mprotect(map + Page + inside, Page, PROT_NONE);
    const size_t most = 256u << 20; // a larger one is left as zeros behind its first part
    memset(map + Page, Garbage, inside < most ? inside : most);
    *out = (uint64_t)(map + Page + aside(bytes)); memset((char*)*out + bytes, Garbage, inside - aside(bytes) - bytes); blocks[*out] = {bytes, map, inside + 2 * Page, ++ids}; used += inside;
    return OK;
}
API int cuMemFree_v2(uint64_t at) {
    BOUND;
    GUARD; if (const int rc = finishAll()) return rc;
    auto it = blocks.find(at);
    if (it == blocks.end()) return complain(INVALID, "an address is freed that is not allocated");
    const bool good = intact(at, it->second);
    used -= paged(it->second.bytes); munmap(it->second.map, it->second.mapped); if (gone.size() > 4096) gone.clear(); gone[it->first] = it->second.bytes; blocks.erase(it);
    return good ? OK : ILLEGAL_ADDRESS;
}
API int cuMemGetAddressRange_v2(uint64_t* base, size_t* bytes, uint64_t at) {
    GUARD; const auto* b = find(at); if (!b) return NOT_FOUND;
    if (base) *base = b->first; if (bytes) *bytes = b->second.bytes; return OK;
}
API int cuPointerGetAttribute(void* out, int id, uint64_t at) {
    GUARD; const auto* b = find(at); if (!b) return INVALID;
    if (id == 7) *(long long*)out = b->second.id; else if (id == 18) *(size_t*)out = paged(b->second.bytes); else return INVALID;
    return OK;
}
API int cuMemsetD32_v2(uint64_t to, unsigned v, size_t n) {
    BOUND; GUARD; if (!holds(to, 4 * n, "a fill")) return INVALID;
    return give(nullptr, [=] { for (size_t i = 0; i < n; i++) ((unsigned*)to)[i] = v; return OK; });
}
// Those without "Async" in the name wait for the card's own queue where the host has a part in the copy, and for no other queue.
API int cuMemcpyHtoD_v2(uint64_t to, const void* from, size_t n) { BOUND; GUARD; if (!holds(to, n, "an upload")) return INVALID; const int rc = finish(*own); memcpy((void*)to, from, n); return rc; }
API int cuMemcpyDtoH_v2(void* to, uint64_t from, size_t n) { BOUND; GUARD; if (!holds(from, n, "a download")) return INVALID; const int rc = finish(*own); memcpy(to, (void*)from, n); return rc; }
API int cuMemcpyHtoDAsync_v2(uint64_t to, const void* from, size_t n, void* s) { BOUND; GUARD; if (!holds(to, n, "an upload")) return INVALID; return give(s, [=] { memcpy((void*)to, from, n); return OK; }, from, n); }
API int cuMemcpyDtoHAsync_v2(void* to, uint64_t from, size_t n, void* s) { BOUND; GUARD; if (!holds(from, n, "a download")) return INVALID; return give(s, [=] { memcpy(to, (void*)from, n); return OK; }, to, n); }
API int cuMemcpyDtoDAsync_v2(uint64_t to, uint64_t from, size_t n, void* s) { BOUND; GUARD; if (!holds(to, n, "a copy") || !holds(from, n, "a copy")) return INVALID; return give(s, [=] { memmove((void*)to, (void*)from, n); return OK; }); }
API int cuMemcpyDtoD_v2(uint64_t to, uint64_t from, size_t n) { return cuMemcpyDtoDAsync_v2(to, from, n, nullptr); }
API int cuMemAllocHost_v2(void** out, size_t bytes) { BOUND; GUARD; if (refused()) return NO_MEMORY; *out = aligned_alloc(Page, paged(bytes ? bytes : 1)); if (!*out) return NO_MEMORY; if (bytes < (64u << 20)) memset(*out, Garbage, bytes); pinned[*out] = bytes; held++; return OK; }
API int cuMemFreeHost(void* at) {
    BOUND; GUARD; auto it = pinned.find(at); if (it == pinned.end()) return complain(INVALID, "memory of the host is given back that was not taken");
    if (awaited(at, it->second)) return complain(INVALID, "memory of the host is given back while a copy that uses it is still to be done");
    pinned.erase(it); free(at); held--; return OK;
}
API int cuMemHostRegister_v2(void* at, size_t bytes, unsigned) {
    GUARD; BOUND;
    const char *from = (char*)at, *to = from + bytes;
    for (auto& [start, end] : registered) if (from < end && start < to) return ALREADY_REGISTERED;
    registered[from] = to; return OK;
}
API int cuMemHostUnregister(void* at) {
    GUARD; BOUND; auto it = registered.find((char*)at); if (it == registered.end()) return NOT_REGISTERED;
    if (awaited(at, it->second - it->first)) return complain(INVALID, "memory of the host is unpinned while a copy that uses it is still to be done");
    registered.erase(it); return OK;
}

// ---- what only this card can do, for the tests (SoftCard.scala)
API void softcard_memory(size_t bytes) { GUARD; smaller = bytes; }
API void softcard_kind(long generation, long integrated) { GUARD; played = generation; ofHost = integrated != 0; }
API void softcard_refuse(long after, long count) { GUARD; refuseAfter = after; refusals = count; }
API long softcard_refusals_left() { GUARD; return refusals; }
API long softcard_held() { GUARD; return (long)blocks.size() + held; }

// ---- streams and events
API int cuStreamCreate(void** out, unsigned flags) {
    BOUND; GUARD; if (flags != 1) return complain(INVALID, "a stream that waits for the card's own queue by itself is not played here");
    held++; others.push_back(std::make_shared<Queue>()); *out = new std::shared_ptr<Queue>(others.back()); return OK;
}
API int cuStreamDestroy_v2(void* s) {
    GUARD; const auto q = queue(s); reach(*q, q->given); others.erase(std::find(others.begin(), others.end(), q)); held--; delete (std::shared_ptr<Queue>*)s; return told();
}
API int cuStreamSynchronize(void* s) { GUARD; return finish(*queue(s)); }
// A wait is for the mark that the event has now: one that is set later does not change it.
API int cuStreamWaitEvent(void* s, void* event, unsigned) { GUARD; const Event e = *(Event*)event; return e.of ? give(s, [e] { reach(*e.of, e.upto); return OK; }) : OK; }
API int cuEventCreate(void** out, unsigned) { BOUND; held++; *out = new Event; return OK; }
API int cuEventDestroy_v2(void* e) { held--; delete (Event*)e; return OK; }
API int cuEventRecord(void* event, void* s) { GUARD; const auto q = queue(s); *(Event*)event = {q, q->given}; return OK; }
API int cuEventSynchronize(void* event) { GUARD; const Event& e = *(Event*)event; if (e.of) reach(*e.of, e.upto); return told(); }

// ---- the compiler
namespace {
struct Program { std::string source, log, file, bounds; };
std::string home() { Dl_info info; dladdr((void*)&home, &info); char real[4096]; std::string at = realpath(info.dli_fname, real) ? real : info.dli_fname; return at.substr(0, at.rfind('/')); }
std::string contents(const std::string& file) { std::string s; if (FILE* f = fopen(file.c_str(), "rb")) { char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); fclose(f); } return s; }
std::string digest(const std::string& s) { uint64_t a = 14695981039346656037ull, b = 1099511628211ull * 31; for (unsigned char c : s) { a = (a ^ c) * 1099511628211ull; b = (b + c) * 6364136223846793005ull + 1442695040888963407ull; } char out[40]; snprintf(out, sizeof out, "%016lx%016lx", (unsigned long)a, (unsigned long)b); return out; }
std::string quoted(const std::string& s) { std::string r = "'"; for (char c : s) r += c == '\'' ? std::string("'\\''") : std::string(1, c); return r + "'"; }
void leaveWord() { static const bool left = [] { if (FILE* f = fopen((home() + "/used").c_str(), "w")) fclose(f); return true; }(); (void)left; }
std::string sources() { static const std::string at = contents(home() + "/softcard-home"); return at.substr(0, at.find('\n')); }
std::string cache() { const char* c = getenv("SOFTCARD_CACHE"); std::string at = c && *c ? c : home() + "/cache"; mkdir(at.c_str(), 0755); return at; }
}
API int nvrtcVersion(int* major, int* minor) { *major = 12; *minor = 8; return 0; }
API int nvrtcGetNumSupportedArchs(int* n) { *n = 6; return 0; }
API int nvrtcGetSupportedArchs(int* out) { const int a[] = {52, 61, 75, 80, 86, 89}; memcpy(out, a, sizeof a); return 0; }
API int nvrtcCreateProgram(void** out, const char* source, const char*, int, void*, void*) { *out = new Program{source, "", "", ""}; return 0; }
API int nvrtcDestroyProgram(void** p) { delete (Program*)*p; *p = nullptr; return 0; }
API int nvrtcCompileProgram(void* program, int n, const char** options) {
    Program& p = *(Program*)program; std::string line, key = p.source;
    static const std::string own = contents(sources() + "/include/device.h") + contents(sources() + "/include/cuda_fp16.h") + contents(sources() + "/translate.py") + contents(sources() + "/module.cpp") + contents(sources() + "/compile.sh");
    for (int i = 0; i < n; i++) if (strstr(options[i], "_BLOCKS=")) p.bounds = "// bounded\n";
    for (int i = 0; i < n; i++) if (!strncmp(options[i], "-D", 2) || !strncmp(options[i], "--gpu", 5)) { line += " " + quoted(options[i]); key += std::string("\n") + options[i]; }
    const std::string base = cache() + "/" + digest(key + own); p.file = base + ".so";
    const int held = open((base + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644); flock(held, LOCK_EX); // another process may be at it
    if (access(p.file.c_str(), R_OK)) {
        if (FILE* f = fopen((base + ".cu").c_str(), "wb")) { fwrite(p.source.data(), 1, p.source.size(), f); fclose(f); }
        const std::string command = quoted(sources() + "/compile.sh") + " " + quoted(base + ".cu") + " " + quoted(p.file) + line + " 2>&1";
        if (FILE* f = popen(command.c_str(), "r")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) p.log.append(b, k); pclose(f); }
    }
    close(held); return access(p.file.c_str(), R_OK) ? 6 : 0;
}
API int nvrtcGetProgramLogSize(void* p, size_t* n) { *n = ((Program*)p)->log.size() + 1; return 0; }
API int nvrtcGetProgramLog(void* p, char* out) { strcpy(out, ((Program*)p)->log.c_str()); return 0; }
static std::string text(void* p) { return ".version 8.0\n.target sm_86\n// softcard " + ((Program*)p)->file + "\n" + ((Program*)p)->bounds; }
API int nvrtcGetPTXSize(void* p, size_t* n) { *n = text(p).size() + 1; return 0; }
API int nvrtcGetPTX(void* p, char* out) { strcpy(out, text(p).c_str()); return 0; }
API int nvrtcGetCUBINSize(void* p, size_t* n) { *n = text(p).size() + 1; return 0; }
API int nvrtcGetCUBIN(void* p, char* out) { return nvrtcGetPTX(p, out); }

// ---- modules and launches
API int cuModuleLoadData(void** out, const void* image) {
    BOUND;
    const char* mark = strstr((const char*)image, "// softcard "); if (!mark) return complain(200, "a module that this driver has not compiled");
    mark += 12; const std::string file(mark, strcspn(mark, "\n"));
    // Two loads of a file are two modules, each with its own shared memory: the loader sees two files.
    void* library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL); if (!library) return complain(200, "%s", dlerror());
    *out = new Module{library, (const soft::Kernel*)dlsym(library, "soft_kernels"), (soft::Thread**)dlsym(library, "soft_self"), (const soft::Runtime**)dlsym(library, "soft_runtime"), strstr(mark, "// bounded") != nullptr};
    return OK;
}
API int cuModuleUnload(void* m) { GUARD; const int rc = finishAll(); delete (Module*)m; return rc; }
API int cuModuleGetFunction(void** out, void* module, const char* name) {
    const Module* m = (const Module*)module;
    for (const soft::Kernel* k = m->kernels; k->name; k++) if (!strcmp(k->name, name)) { *out = new Function{m, k}; return OK; }
    return NOT_FOUND;
}
API int cuFuncLoad(void*) { return OK; }
API int cuFuncGetParamCount(void* f, size_t* n) { *n = ((Function*)f)->kernel->count; return OK; }
API int cuFuncGetParamInfo(void* f, size_t i, size_t* offset, size_t* size) {
    const soft::Kernel* k = ((Function*)f)->kernel; if (i >= (size_t)k->count) return INVALID;
    size_t at = 0; for (size_t j = 0; j <= i; j++) { const size_t n = k->sizes[j], by = n >= 8 ? 8 : n; at = (at + by - 1) / by * by; if (j < i) at += n; }
    if (offset) *offset = at; if (size) *size = k->sizes[i]; return OK;
}
API int cuFuncGetAttribute(int* out, int id, void*) { *out = id == 0 ? 1024 : id == 4 ? 32 : 0; return OK; }
API int cuFuncSetAttribute(void* f, int id, int bytes) { if (id != 8 || bytes < 0 || bytes > mostShared()) return INVALID; ((Function*)f)->sharing = bytes; return OK; }
// A compiler may give a kernel that reads through page tables more registers than its neighbour in the file, so that fewer of its blocks
// fit at once, unless the file is compiled with the count that has to fit.
API int cuOccupancyMaxActiveBlocksPerMultiprocessor(int* out, void* f, int threads, size_t) {
    const Function* of = (const Function*)f; const bool fewer = strstr(of->kernel->name, "paged") && !of->module->bounded;
    *out = threads ? (fewer ? 1536 : 2048) / threads : 1; return OK;
}
API int cuLaunchKernel(void* f, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz, unsigned shared, void* stream, void** args, void**) {
    BOUND; GUARD; const Function* of = (const Function*)f;
    return launchLater(stream, {of, x, y, z, bx, by, bz, shared}, std::make_shared<Values>(taken(of, args)));
}

// ---- graphs: the launches in their order, each with a copy of its arguments. New arguments are for the launches after them.
namespace {
struct Params { Launch launch; void** args; };
struct Node { void* name; Launch launch; std::shared_ptr<Values> args; };
struct Graph { std::vector<Node> nodes; };
void set(Node& n, const Params& p) { n.launch = p.launch; n.args = std::make_shared<Values>(taken(p.launch.function, p.args)); }
}
API int cuGraphCreate(void** out, unsigned) { *out = new Graph; return OK; }
API int cuGraphAddKernelNode_v2(void** out, void* graph, void* const*, size_t, const Params* p) {
    static std::atomic<uintptr_t> names{0}; auto& nodes = ((Graph*)graph)->nodes; *out = (void*)++names;
    nodes.push_back({*out, {}, nullptr}); set(nodes.back(), *p); return OK;
}
API int cuGraphInstantiateWithFlags(void** out, void* graph, uint64_t) { *out = new Graph(*(Graph*)graph); return OK; }
API int cuGraphExecKernelNodeSetParams_v2(void* graph, void* node, const Params* p) {
    GUARD; for (auto& n : ((Graph*)graph)->nodes) if (n.name == node) { set(n, *p); return OK; }
    return INVALID;
}
API int cuGraphLaunch(void* graph, void* stream) {
    BOUND; GUARD; for (auto& n : ((Graph*)graph)->nodes) if (const int rc = launchLater(stream, n.launch, n.args)) return rc;
    return OK;
}
API int cuGraphExecDestroy(void* g) { delete (Graph*)g; return OK; }
API int cuGraphDestroy(void* g) { delete (Graph*)g; return OK; }

// ---- cuBLAS: column-major products of FP32 (0) and FP16 (2) matrices
API int cublasCreate_v2(void** out) { *out = (void*)1; return 0; }
API int cublasDestroy_v2(void*) { return 0; }
API int cublasGetVersion_v2(void*, int* out) { *out = 120800; return 0; }
API int cublasSetWorkspace_v2(void*, uint64_t, size_t) { return 0; }
static size_t extent(int inner, int outer, int lead, int type) { return outer ? ((size_t)(outer - 1) * lead + inner) * (type ? 2 : 4) : 0; }
static std::vector<float> dense(uint64_t at, int rows, int cols, int lead, int type) {
    std::vector<float> r((size_t)rows * cols);
    for (int j = 0; j < cols; j++) for (int i = 0; i < rows; i++) { const size_t k = (size_t)j * lead + i; r[(size_t)j * rows + i] = type ? (float)((const _Float16*)at)[k] : ((const float*)at)[k]; }
    return r;
}
static int product(int ta, int tb, int m, int n, int k, float scale, uint64_t a, int at, int lda, uint64_t b, int bt, int ldb, float keep, uint64_t c, int ct, int ldc) {
    if ((at | bt | ct) & ~2) return complain(3, "a cuBLAS product of types %d, %d and %d", at, bt, ct);
    const int ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n;
    if (!holds(a, extent(ar, ac, lda, at), "a product's first matrix") || !holds(b, extent(br, bc, ldb, bt), "a product's second matrix") || !holds(c, extent(m, n, ldc, ct), "a product's result")) return 7;
    const std::vector<float> A = dense(a, ar, ac, lda, at), B = dense(b, br, bc, ldb, bt); std::vector<float> column(m);
    for (int j = 0; j < n; j++) {
        std::fill(column.begin(), column.end(), 0.0f);
        for (int i = 0; ta && i < m; i++) { float s = 0; for (int l = 0; l < k; l++) s += A[(size_t)i * ar + l] * (tb ? B[(size_t)l * br + j] : B[(size_t)j * br + l]); column[i] = s; }
        for (int l = 0; !ta && l < k; l++) { const float v = tb ? B[(size_t)l * br + j] : B[(size_t)j * br + l]; const float* x = &A[(size_t)l * ar]; for (int i = 0; i < m; i++) column[i] += x[i] * v; }
        for (int i = 0; i < m; i++) {
            const size_t to = (size_t)j * ldc + i; const float old = keep == 0 ? 0 : ct ? (float)((_Float16*)c)[to] : ((float*)c)[to], v = scale * column[i] + (keep == 0 ? 0 : keep * old);
            if (ct) ((_Float16*)c)[to] = (_Float16)v; else ((float*)c)[to] = v;
        }
    }
    return 0;
}
// The two factors are read when the product is given; the matrices, and the lists of them, when it is done.
API int cublasGemmEx(void*, int ta, int tb, int m, int n, int k, const void* alpha, uint64_t a, int at, int lda, uint64_t b, int bt, int ldb, const void* beta, uint64_t c, int ct, int ldc, int, int) {
    GUARD; const float scale = *(const float*)alpha, keep = *(const float*)beta;
    return give(nullptr, [=] { return product(ta, tb, m, n, k, scale, a, at, lda, b, bt, ldb, keep, c, ct, ldc) ? LAUNCH_FAILED : OK; });
}
API int cublasGemmBatchedEx(void*, int ta, int tb, int m, int n, int k, const void* alpha, uint64_t a, int at, int lda, uint64_t b, int bt, int ldb, const void* beta, uint64_t c, int ct, int ldc, int batch, int, int) {
    GUARD; if (!holds(a, 8 * (size_t)batch, "a list of matrices") || !holds(b, 8 * (size_t)batch, "a list of matrices") || !holds(c, 8 * (size_t)batch, "a list of matrices")) return 7;
    const float scale = *(const float*)alpha, keep = *(const float*)beta;
    return give(nullptr, [=] {
        for (int i = 0; i < batch; i++) if (product(ta, tb, m, n, k, scale, ((uint64_t*)a)[i], at, lda, ((uint64_t*)b)[i], bt, ldb, keep, ((uint64_t*)c)[i], ct, ldc)) return LAUNCH_FAILED;
        return OK;
    });
}

// ---- the management library: a quiet card at a steady clock
API int nvmlInit_v2() { return 0; }
API int nvmlShutdown() { return 0; }
API int nvmlDeviceGetHandleByPciBusId_v2(const char*, void** out) { *out = (void*)1; return 0; }
API int nvmlDeviceGetCurrentClocksEventReasons(void*, unsigned long long* out) { *out = 0; return 0; }
API int nvmlDeviceGetCurrentClocksThrottleReasons(void*, unsigned long long* out) { *out = 0; return 0; }
API int nvmlDeviceGetViolationStatus(void*, int, void* out) { memset(out, 0, 16); return 0; }
API int nvmlDeviceGetClockInfo(void*, int, unsigned* out) { *out = 1500; return 0; }
API int nvmlDeviceGetEnforcedPowerLimit(void*, unsigned* out) { *out = 100000; return 0; }
API int nvmlDeviceGetPowerManagementDefaultLimit(void*, unsigned* out) { *out = 100000; return 0; }
API int nvmlDeviceGetComputeRunningProcesses_v3(void*, unsigned* n, void*) { *n = 0; return 0; }
