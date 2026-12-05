#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Read directly into one allocator-owned tensor. No file mapping or tensor-sized staging copy.
int vmlx_resident_file_array(void **result, int32_t fd, uint64_t offset,
                             size_t length, const int32_t *dims, int32_t rank,
                             int32_t dtype);

// Batch-read multiple allocator-owned tensors from one file descriptor with a single
// fstat/F_NOCACHE/fstat pair and a 4 MiB page-aligned streaming window (eliminates per-tensor
// syscall and 16 KiB boundary page re-read storms on multi-thousand-tensor shards).
int vmlx_resident_file_arrays_batch(void **results, int32_t fd,
                                    const uint64_t *offsets,
                                    const size_t *lengths,
                                    const int32_t *dims_flat,
                                    const int32_t *rank_offsets,
                                    const int32_t *ranks,
                                    const int32_t *dtypes,
                                    int32_t count);
#ifdef __cplusplus
}
#endif
