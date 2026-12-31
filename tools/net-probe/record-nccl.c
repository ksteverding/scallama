// A single test thread runs one rank. Host allocations stand in for its GPU
// buffers. The stream writes its result only when the second query succeeds.
#include <errno.h>
#include <nccl.h>
#include <stdlib.h>
#include <string.h>

enum { bad_sum = 1, bad_gather, fail_async, fail_alloc, fail_tls, fail_finalize, old_version, fail_init,
       fail_enqueue, fail_query, fail_status, fail_last, no_tls, peer_no_tls };
enum { reduce = 1, gather = 2 };

struct CUstream_st {
    int live, pending, queried, checked;
};

struct ncclComm {
    enum { empty, ready, finalized, destroyed, aborted } state;
    int rank, ranks;
};

static struct recording {
    int mode, injected, version, device, encrypted, made_id;
    struct CUstream_st stream;
    struct ncclComm comm, local;
    int32_t *input, *output;
    size_t capacity, output_bytes, count;
    int result, read_back, batched, enqueues, waits, phase;
} run;

// Select a fault before a run. Zero checks the run and resets the recorder.
int probe_test(int next) {
    if (run.input || run.output || run.stream.live ||
        run.comm.state == ready || run.comm.state == finalized ||
        run.local.state == ready || run.local.state == finalized) return EBUSY;
    if (!next) {
        if (!run.mode && (run.comm.state != destroyed || run.read_back != (reduce | gather) ||
                          run.batched != (reduce | gather))) return EINVAL;
        if (run.mode && (!run.injected || run.comm.state == destroyed)) return EINVAL;
        if (run.mode == old_version && run.device) return EINVAL;
        if (run.mode >= no_tls && (run.made_id || run.comm.state != empty)) return EINVAL;
    }
    run = (struct recording){.mode = next};
    return 0;
}

static int fault(int mode) {
    if (mode != run.mode) return 0;
    run.injected = 1;
    return 1;
}

ncclResult_t ncclGetVersion(int *version) {
    if (!version || run.version) return ncclInvalidUsage;
    *version = run.version = fault(old_version) ? 23100 : NCCL_VERSION(2, 32, 7);
    return ncclSuccess;
}

int cudaSetDevice(int device) {
    if (!run.version || run.device || device != 0) return EINVAL;
    run.device = 1;
    return 0;
}

int cudaStreamCreate(cudaStream_t *out) {
    if (!out || !run.device || run.stream.live) return EINVAL;
    run.stream.live = 1;
    *out = &run.stream;
    return 0;
}

int cudaMalloc(void **out, size_t bytes) {
    if (!out || !run.stream.live || run.output || !bytes || bytes % sizeof(int32_t)) return EINVAL;
    if (!run.input) {
        if (bytes > 65536) return EINVAL;
        run.capacity = bytes;
        *out = run.input = malloc(bytes);
    } else {
        if (bytes < 2 * run.capacity || bytes > 4 * run.capacity) return EINVAL;
        if (fault(fail_alloc)) return 2;
        run.output_bytes = bytes;
        *out = run.output = malloc(bytes);
    }
    return *out ? 0 : ENOMEM;
}

ncclResult_t ncclSetEncryption(const ncclEncryptionConfig_t *config) {
    if (!run.output || run.encrypted || !config || config->size != sizeof(*config) ||
        config->magic != NCCL_API_MAGIC || config->version != (unsigned)run.version ||
        config->mode != NCCL_ENCRYPTION_MODE_PSK || !config->psk ||
        strspn(config->psk, "0123456789abcdef") != 64 || config->psk[64]) return ncclInvalidArgument;
    if (fault(fail_tls)) return ncclSystemError;
    run.encrypted = 1;
    return ncclSuccess;
}

static ncclUniqueId identifier(void) {
    ncclUniqueId id;
    for (size_t i = 0; i < sizeof(id.internal); i++) id.internal[i] = (char)(37 * i + 11);
    return id;
}

ncclResult_t ncclCommInitAll(ncclComm_t *out, int ndev, const int *devlist) {
    if (!out || ndev != 1 || devlist || !run.encrypted || run.made_id || run.local.state != empty)
        return ncclInvalidUsage;
    run.local = (struct ncclComm){ready, 0, 1};
    *out = &run.local;
    if (fault(no_tls)) return ncclInvalidUsage;
    fault(peer_no_tls);
    return ncclSuccess;
}

ncclResult_t ncclGetUniqueId(ncclUniqueId *out) {
    if (!out || !run.encrypted || run.made_id || run.comm.state != empty) return ncclInvalidUsage;
    *out = identifier();
    run.made_id = 1;
    return ncclSuccess;
}

ncclResult_t ncclCommInitRank(ncclComm_t *out, int ranks, ncclUniqueId id, int rank) {
    ncclUniqueId expected = identifier();
    if (!out || !run.encrypted || run.comm.state != empty || ranks < 2 || ranks > 4 ||
        rank < 0 || rank >= ranks || (rank == 0) != run.made_id ||
        run.output_bytes != ranks * run.capacity || memcmp(&id, &expected, sizeof(id))) return ncclInvalidArgument;
    run.comm = (struct ncclComm){ready, rank, ranks};
    *out = &run.comm;
    if (fault(fail_init)) return ncclSystemError;
    return ncclSuccess;
}

static int32_t value(int rank, size_t element) {
    return (1 << (rank * 3)) * 1000000 + element * sizeof(int32_t) + 1;
}

static size_t result_count(void) {
    return run.count * (run.result == gather ? run.comm.ranks : 1);
}

int cudaMemcpy(void *dst, const void *src, size_t bytes, int kind) {
    if (!dst || !src || run.comm.state != ready || run.stream.pending || !bytes) return EINVAL;
    if (kind == 1) {
        if (dst != run.input || src == run.input || src == run.output || run.result ||
            bytes > run.capacity || bytes % sizeof(int32_t)) return EINVAL;
        memcpy(dst, src, bytes);
        run.count = bytes / sizeof(int32_t);
        for (size_t i = 0; i < run.count; i++)
            if (run.input[i] != value(run.comm.rank, i)) return EINVAL;
    } else if (kind == 2) {
        if (src != run.output || dst == run.input || dst == run.output || !run.result ||
            bytes != result_count() * sizeof(int32_t)) return EINVAL;
        if (!run.mode) {
            // test.py requests three warm-ups and twelve samples, then two batches.
            int calls = run.phase % 2 ? 12 : 3;
            if (run.enqueues != calls || run.waits != (run.phase < 2 ? calls : 1)) return EINVAL;
            run.enqueues = run.waits = 0;
            run.phase = (run.phase + 1) % 4;
        }
        memcpy(dst, src, bytes);
        run.read_back |= run.result;
        run.result = 0;
    } else return EINVAL;
    return 0;
}

// A batch can enqueue the same operation many times before waiting once.
static ncclResult_t enqueue(int op, const void *src, void *dst, size_t count,
                            ncclDataType_t type, ncclComm_t comm, cudaStream_t stream) {
    if (comm != &run.comm || comm->state != ready || stream != &run.stream || !run.stream.live ||
        src != run.input || dst != run.output || !count || count != run.count || type != ncclInt32 ||
        run.stream.queried || (run.stream.pending && run.stream.pending != op)) return ncclInvalidArgument;
    if (run.stream.pending && fault(fail_enqueue)) return ncclSystemError;
    run.enqueues++;
    if (run.stream.pending) run.batched |= op;
    run.stream.pending = op;
    return ncclSuccess;
}

ncclResult_t ncclAllReduce(const void *src, void *dst, size_t count, ncclDataType_t type,
                           ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream) {
    if (op != ncclSum) return ncclInvalidArgument;
    return enqueue(reduce, src, dst, count, type, comm, stream);
}

ncclResult_t ncclAllGather(const void *src, void *dst, size_t count, ncclDataType_t type,
                           ncclComm_t comm, cudaStream_t stream) {
    return enqueue(gather, src, dst, count, type, comm, stream);
}

ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t *status) {
    if (comm != &run.comm || comm->state != ready || !status) return ncclInvalidUsage;
    if (fault(fail_status)) return ncclSystemError;
    run.stream.checked = run.stream.queried;
    *status = run.stream.pending && fault(fail_async) ? ncclRemoteError : ncclSuccess;
    if (!run.stream.pending && fault(fail_last)) *status = ncclRemoteError;
    return ncclSuccess;
}

int cudaStreamQuery(cudaStream_t stream) {
    if (stream != &run.stream || !run.stream.live || !run.stream.pending) return EINVAL;
    if (fault(fail_query)) return EIO;
    if (!run.stream.queried) {
        run.stream.queried = 1;
        return 600; // cudaErrorNotReady
    }
    if (!run.stream.checked) return EINVAL;
    run.waits++;
    run.result = run.stream.pending;
    run.stream = (struct CUstream_st){.live = 1};
    if (run.result == reduce) memset(run.output, 0, run.count * sizeof(int32_t));
    for (int rank = 0; rank < run.comm.ranks; rank++) {
        for (size_t i = 0; i < run.count; i++) {
            int32_t n = rank == run.comm.rank ? run.input[i] : value(rank, i);
            if (run.result == reduce) run.output[i] += n;
            else run.output[rank * run.count + i] = n;
        }
    }
    if (fault(run.result == reduce ? bad_sum : bad_gather)) run.output[result_count() - 1]++;
    return 0;
}

ncclResult_t ncclCommFinalize(ncclComm_t comm) {
    if (comm != &run.comm || comm->state != ready || run.stream.pending || run.result) return ncclInvalidUsage;
    if (fault(fail_finalize)) return ncclSystemError;
    comm->state = finalized;
    return ncclSuccess;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
    if (comm == &run.local && comm->state == ready) {
        comm->state = destroyed;
        return ncclSuccess;
    }
    if (comm != &run.comm || comm->state != finalized) return ncclInvalidUsage;
    comm->state = destroyed;
    return ncclSuccess;
}

ncclResult_t ncclCommAbort(ncclComm_t comm) {
    if ((comm != &run.comm && comm != &run.local) || comm->state != ready) return ncclInvalidUsage;
    comm->state = aborted;
    run.stream.pending = 0;
    return ncclSuccess;
}

int cudaFree(void *ptr) {
    if (!ptr || run.comm.state == ready || run.comm.state == finalized) return EINVAL;
    if (ptr == run.output) run.output = NULL;
    else if (ptr == run.input) run.input = NULL;
    else return EINVAL;
    free(ptr);
    return 0;
}

int cudaStreamDestroy(cudaStream_t stream) {
    if (stream != &run.stream || !run.stream.live || run.input || run.output) return EINVAL;
    run.stream.live = 0;
    return 0;
}
