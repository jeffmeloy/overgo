// Block-quantized prompt matrix products. Keep the activation multiplier
// in float and round its reciprocal separately, as in the D4 Q8 layout.
extern "C" __global__ void mmq_quantize_f32(const float * input, unsigned char * output, unsigned blocks) {
    const unsigned block = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (block >= blocks) return;
    float x = input[(size_t)block * 32 + lane];
    float peak = fabsf(x);
    for (unsigned step = 16; step; step >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
    }
    float inv = peak == 0 ? 0 : 127.0f / peak;
    unsigned char * dst = output + (size_t)block * Q8_INPUT_BLOCK_BYTES;
    if (lane == 0) *reinterpret_cast<float *>(dst) = peak == 0 ? 0 : 1.0f / inv;
    reinterpret_cast<signed char *>(dst + sizeof(float))[lane] = (signed char)roundf(x * inv);
}

// A block owns a 64x64 quadrant of a 128x128 tile, and each of its warps one piece of the tile's inner dimension
// between two of the reference's stream-K boundaries, which fall in groups of 256 values. The pieces run at once and
// the warps then add them in the reference's order, one warp between two barriers: the partials in reverse and the
// tail last. A tile cut into more pieces than the block has warps takes them in rounds.
extern "C" __global__ void mmq_product_f32(
        const unsigned char * left, const unsigned char * right, float * output,
        unsigned inner, unsigned m, unsigned n, unsigned partitions) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    const unsigned group = lane / 4, col = lane % 4;
    const unsigned x = blockIdx.x * 64, y = blockIdx.y * 64;
    const unsigned cols = (n + 127) / 128, tiles = cols * ((m + 127) / 128);
    const unsigned tile = x / 128 * cols + y / 128;
    const unsigned count = inner / 32, start = tile * count;
    const unsigned end = ((size_t)(start + count) * partitions + tiles * count - 1) / (tiles * count);
    unsigned part = end, stop = count, turn = 0;
    bool first = true, holds = false, assigns = false;
    float sum[4][8][4];
    for (;;) {
        unsigned limit = (size_t)(--part) * tiles * count / partitions;
        limit -= limit % count % 8;
        unsigned begin = max(start, limit) - start;
        if (begin >= stop) continue;
        if (first && stop == count && begin > 0) {
            stop = begin;
            continue;
        }
        if (turn % warps == warp) {
            holds = true;
            assigns = first;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) sum[i][j][r] = 0;
                }
            }
            for (unsigned k = begin; k < stop; ++k) {
                unsigned a[4][4], b[8][2];
                float da[4][2], db[8][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        unsigned index = min(x + 16*i + group + 8*r, m - 1);
                        const unsigned char * p = left + ((size_t)index * count + k) * 34;
                        da[i][r] = __half2float(*reinterpret_cast<const __half *>(p));
                        a[i][r] = load_i32_unaligned(p + 2 + col*4);
                        a[i][r+2] = load_i32_unaligned(p + 18 + col*4);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned char * p = right + ((size_t)min(y + 8*j + group, n-1) * count + k) * Q8_INPUT_BLOCK_BYTES;
                    b[j][0] = *reinterpret_cast<const unsigned *>(p + 4 + 4*col);
                    b[j][1] = *reinterpret_cast<const unsigned *>(p + 20 + 4*col);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        unsigned index = min(y + 8*j + 2*col + r, n - 1);
                        db[j][r] = *reinterpret_cast<const float *>(right + ((size_t)index * count + k) * Q8_INPUT_BLOCK_BYTES);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d[4] = {};
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
#pragma unroll
                        for (int r = 0; r < 4; ++r) sum[i][j][r] += d[r] * da[i][r/2] * db[j][r%2];
                    }
                }
            }
        }
        const bool tail = stop == count;
        if (++turn % warps == 0 || tail) {
            for (unsigned adds = 0; adds < warps; ++adds) {
                if (adds == warp && holds) {
                    holds = false;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                unsigned row = y + 8*j + 2*col + r%2, column = x + 16*i + group + 8*(r/2);
                                if (row < n && column < m) {
                                    size_t at = (size_t)row * m + column;
                                    output[at] = assigns ? sum[i][j][r] : output[at] + sum[i][j][r];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tail) break;
        first = false;
        stop = begin == 0 ? count : begin;
        if (begin == 0) part = end;
    }
}

// Residual RMS uses float4 groups. Per-head RMS next to rotary uses scalar
// lanes. A different sum can cross a rounding boundary in the following MMQ.
extern "C" __global__ void mmq_norm_f32(const float * x, const float * add, const float * weight,
        float * out, unsigned width, float epsilon) {
    __shared__ float partial[32];
    const unsigned t = threadIdx.x, lane = t % 32;
    const size_t offset = (size_t)blockIdx.x * width;
    float sum = 0;
    if (width == 128) {
        if (t < width) {
            float a = __fadd_rn(x[offset+t], add ? add[offset+t] : 0);
            sum = __fmul_rn(a, a);
        }
    } else {
        for (unsigned i = t; i < width/4; i += blockDim.x) {
            float4 a = load_f32x4_any(x + offset + 4*i);
            if (add) {
                float4 b = load_f32x4_any(add + offset + 4*i);
                a.x = __fadd_rn(a.x, b.x);
                a.y = __fadd_rn(a.y, b.y);
                a.z = __fadd_rn(a.z, b.z);
                a.w = __fadd_rn(a.w, b.w);
            }
            float pair = __fmaf_rn(a.x, a.x, __fmul_rn(a.y, a.y));
            sum = __fadd_rn(sum, __fmaf_rn(a.w, a.w, __fmaf_rn(a.z, a.z, pair)));
        }
    }
    for (int s = 16; s; s >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, s));
    if (lane == 0) partial[t/32] = sum;
    __syncthreads();
    sum = lane < blockDim.x/32 ? partial[lane] : 0;
    for (int s = 16; s; s >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, s));
    float d = rms_inverse(sum, (float)width, epsilon);
    for (unsigned i = t; i < width; i += blockDim.x) {
        float a = __fadd_rn(x[offset+i], add ? add[offset+i] : 0);
        out[offset+i] = __fmul_rn(__fmul_rn(a, d), weight[i]);
    }
}

// b13584 norm.cu uses the raw second moment and a warp-first reduction.
extern "C" __global__ void mmq_layer_norm_f32(const float * input, const float * weight,
        const float * bias, float * output, unsigned width, float epsilon) {
    __shared__ float partial[32];
    const size_t offset = (size_t) blockIdx.x * width;
    float sum = 0.0f, squares = 0.0f;
    for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
        const float x = input[offset + c];
        sum = __fadd_rn(sum, x);
        squares = __fmaf_rn(x, x, squares);
    }
    const auto reduce = [&](float x) {
        unsigned lane = threadIdx.x % 32;
        for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, i));
        if (lane == 0) partial[threadIdx.x / 32] = x;
        __syncthreads();
        x = lane < blockDim.x / 32 ? partial[lane] : 0.0f;
        __syncthreads();
        for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, i));
        return x;
    };
    const float inv = approximate_reciprocal((float) width);
    const float mean = __fmul_rn(reduce(sum), inv);
    const float variance = __fmaf_rn(reduce(squares), inv, -__fmul_rn(mean, mean));
    const float scale = rsqrtf(__fadd_rn(variance, epsilon));
    for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
        const float x = __fmul_rn(__fsub_rn(input[offset + c], mean), scale);
        output[offset + c] = __fmaf_rn(x, weight[c], bias[c]);
    }
}

// b13584 unary.cu preserves the negative tail past erff saturation.
extern "C" __global__ void mmq_gelu_erf_f32(const float * input, float * output, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = input[i], z = x * 0.7071067811865475f;
    output[i] = 0.5f * x * (x < -5.5f ? erfcf(-z) : 1.0f + erff(z));
}

extern "C" __global__ void mmq_rotary_normal_f32(const float * input, const unsigned * positions,
        float * output, unsigned width, unsigned heads, float theta_scale, unsigned pairs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned row = i / (width/2), pair = i % (width/2);
    float s, c;
    sincosf(positions[row/heads] * powf(theta_scale, (float)pair), &s, &c);
    const float a = input[2*i], b = input[2*i+1];
    output[2*i] = __fmaf_rn(a,c,-__fmul_rn(b,s));
    output[2*i+1] = __fmaf_rn(a,s,__fmul_rn(b,c));
}

extern "C" __global__ void mmq_rotary_f32(const float * input, const unsigned * positions,
        float * output, unsigned width, unsigned heads, float theta_scale, unsigned pairs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const unsigned row = i / (width/2), pair = i % (width/2);
    float s, c;
    sincosf(positions[row/heads] * powf(theta_scale, (float)pair), &s, &c);
    const unsigned lo = row * width + pair, hi = lo + width/2;
    const float a = input[lo], b = input[hi];
    output[lo] = __fmaf_rn(a,c,-__fmul_rn(b,s));
    output[hi] = __fmaf_rn(b,c,__fmul_rn(a,s));
}

// Each block produces 16 rows by 16 columns from the ordinary Q8 input.
// Keep the existing dp4a sums exactly. Warp w takes its lanes w+8*i,
// folds offsets 16 and 8 in registers and leaves offsets 4,2,1 to a
// single thread per output. The integer dot covers one scale block.
extern "C" __global__ void mid_q8_product_f32(
        const unsigned char * left, const unsigned char * right, float * output,
        unsigned inner, unsigned m, unsigned n) {
    __shared__ float partial[8][8][32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned group = lane / 4, col = lane % 4;
    const unsigned x = blockIdx.x * 16, y = blockIdx.y * 16, count = inner / 32;
    float sum[4][8] = {};
    for (unsigned base = warp; base < count; base += 32) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned k = base + 8*i;
            if (k >= count) continue;
            unsigned a[4];
            float da[2];
#pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                unsigned row = min(x + group + 8*r, m - 1);
                const unsigned char * p = left + ((size_t)row * count + k) * Q8_0_BLOCK_BYTES;
                da[r] = __half2float(*reinterpret_cast<const __half *>(p));
                a[r] = load_i32_unaligned(p + 2 + col*4);
                a[r+2] = load_i32_unaligned(p + 18 + col*4);
            }
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned char * p = right + ((size_t)min(y + 8*j + group, n-1) * count + k) * Q8_INPUT_BLOCK_BYTES;
                unsigned b0 = *reinterpret_cast<const unsigned *>(p + 4 + 4*col);
                unsigned b1 = *reinterpret_cast<const unsigned *>(p + 20 + 4*col);
                float db[2];
#pragma unroll
                for (unsigned r = 0; r < 2; ++r) {
                    unsigned index = min(y + 8*j + 2*col + r, n - 1);
                    db[r] = *reinterpret_cast<const float *>(right + ((size_t)index * count + k) * Q8_INPUT_BLOCK_BYTES);
                }
                int d[4] = {};
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#pragma unroll
                for (unsigned r = 0; r < 4; ++r)
                    sum[i][4*j+r] += (da[r/2] * db[r%2]) * (float)d[r];
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < 8; ++r)
        partial[warp][r][lane] = (sum[0][r]+sum[2][r]) + (sum[1][r]+sum[3][r]);
    __syncthreads();
    unsigned row = x + group + 8*((warp/2)%2), column = y + 8*(warp/4) + 2*col + warp%2;
    if (row < m && column < n) {
        float s[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            s[i] = partial[i][warp][lane] + partial[i+4][warp][lane];
        output[(size_t)column*m + row] = (s[0]+s[2]) + (s[1]+s[3]);
    }
}
