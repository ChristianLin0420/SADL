/* Lossless independent image blocks for shared random access. */
#include <stdint.h>
#include <lz4.h>
#define N (224*224*3)
#define STRIDE LZ4_COMPRESSBOUND(N)

int pack(int n, const char *images, char *out, int32_t *sizes) {
    int ok=1;
    #pragma omp parallel for reduction(&:ok)
    for (int i=0;i<n;i++) {
        sizes[i]=LZ4_compress_default(images+(int64_t)i*N,out+(int64_t)i*STRIDE,N,STRIDE);
        ok &= sizes[i]>0;
    }
    return ok;
}

int unpack(int n, const char *blocks, const int64_t *offset, const int64_t *idx,char *out) {
    int ok=1;
    #pragma omp parallel for reduction(&:ok)
    for(int i=0;i<n;i++) {
        int64_t j=idx[i];
        ok &= LZ4_decompress_safe(blocks+offset[j],out+(int64_t)i*N,offset[j+1]-offset[j],N)==N;
    }
    return ok;
}
