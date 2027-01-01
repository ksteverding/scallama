// What every compiled kernel source gets behind it: the places where the driver puts the running
// thread and itself, the anchor of the 32-bit addresses of shared memory, and the room for the
// shared memory whose size a launch gives.
extern "C" {
__attribute__((visibility("default"))) soft::Thread* soft_self;
__attribute__((visibility("default"))) const soft::Runtime* soft_runtime;
char soft_anchor;
__attribute__((visibility("default"), aligned(64))) char soft_room[128 * 1024 + sizeof(soft::Fence)];
}

// What the compiler calls where a kernel does what a real card refuses or answers in another way (compile.sh). All it passes begins with the place.
namespace soft {
struct Place { const char* file; unsigned line, column; };
[[noreturn]] __attribute__((cold)) void refuse(const void* at, const char* what) { soft_runtime->fail(what, ((const Place*)at)->line); }
}
extern "C" {
[[noreturn]] __attribute__((visibility("hidden"))) void __ubsan_handle_type_mismatch_v1_abort(void* at, void*) { soft::refuse(at, "an access to an address that is no multiple of the size of the value"); }
[[noreturn]] __attribute__((visibility("hidden"))) void __ubsan_handle_out_of_bounds_abort(void* at, void*) { soft::refuse(at, "an index outside of its array"); }
[[noreturn]] __attribute__((visibility("hidden"))) void __ubsan_handle_shift_out_of_bounds_abort(void* at, void*, void*) { soft::refuse(at, "a shift by more bits than the number has"); }
[[noreturn]] __attribute__((visibility("hidden"))) void __ubsan_handle_divrem_overflow_abort(void* at, void*, void*) { soft::refuse(at, "a division by zero"); }
}
