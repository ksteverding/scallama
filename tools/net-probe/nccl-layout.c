#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <nccl.h>

#define VALUE(name, expr) printf(#name "=%lld\n", (long long)(expr))
#define FIELD(name, member) VALUE(name, offsetof(ncclEncryptionConfig_t, member))

int main(void) {
    VALUE(INT_SIZE, sizeof(int));
    VALUE(UINT_SIZE, sizeof(unsigned int));
    VALUE(SIZE_T_SIZE, sizeof(size_t));
    VALUE(POINTER_SIZE, sizeof(void *));
    VALUE(COMM_SIZE, sizeof(ncclComm_t));
    VALUE(STREAM_SIZE, sizeof(cudaStream_t));
    VALUE(RESULT_SIZE, sizeof(ncclResult_t));
    VALUE(TYPE_SIZE, sizeof(ncclDataType_t));
    VALUE(OP_SIZE, sizeof(ncclRedOp_t));
    VALUE(ENCRYPTION_MODE_SIZE, sizeof(ncclEncryptionMode_t));
    VALUE(SUCCESS, ncclSuccess);
    VALUE(INT32, ncclInt32);
    VALUE(SUM, ncclSum);

    VALUE(ID_BYTES, NCCL_UNIQUE_ID_BYTES);
    VALUE(ID_SIZE, sizeof(ncclUniqueId));
    VALUE(ID_ALIGN, _Alignof(ncclUniqueId));
    VALUE(ID_INTERNAL, offsetof(ncclUniqueId, internal));

    VALUE(ENCRYPTION_SIZE, sizeof(ncclEncryptionConfig_t));
    VALUE(ENCRYPTION_ALIGN, _Alignof(ncclEncryptionConfig_t));
    FIELD(SIZE, size);
    FIELD(MAGIC, magic);
    FIELD(VERSION, version);
    FIELD(MODE, mode);
    FIELD(PSK, psk);

    const ncclEncryptionConfig_t initial = NCCL_ENCRYPTION_CONFIG_INITIALIZER;
    VALUE(INITIAL_SIZE, initial.size);
    // Java prints the magic number as a signed int.
    VALUE(API_MAGIC, (int32_t)initial.magic);
    VALUE(VERSION_CODE, initial.version);
    VALUE(MODE_NONE, initial.mode);
    VALUE(INITIAL_PSK, (intptr_t)initial.psk);
    VALUE(MODE_PSK, NCCL_ENCRYPTION_MODE_PSK);
    return 0;
}
