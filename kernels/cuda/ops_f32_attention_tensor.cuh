// ops_f32_attention_tensor.cuh: attention on tensor cores, the BF16 native and in-registers kernels and the flash
// kernels, with concatenation, in ops_f32.cu's order after ops_f32_attention.cuh. ops_f32.cu includes it once; it
// compiles only there.

// attention_bf16_stage_rows issues one 64-token panel's cp.async copies of a
// pre-packed BF16 tensor into the given shared stage (16 bytes = 8 bf16
// channels per copy; pointer pre-offset to the sequence and KV head); rows
// past the sequence zero-fill directly.
template <bool FULL_TILE = false>
__device__ __forceinline__ void attention_bf16_stage_rows(
        const unsigned short * base,
        __nv_bfloat16 * stage,
        unsigned int tile_base,
        unsigned int key_value_tokens,
        unsigned int token_stride,
        unsigned int head_width,
        unsigned int BN) {
    const unsigned int W = 128u;
    const unsigned int LD = W + 8u;
    const unsigned int copies = BN * (W / 8u);
#pragma unroll
    for (unsigned int copy = threadIdx.x; copy < copies; copy += blockDim.x) {
        const unsigned int token = copy >> 4;
        const unsigned int channel = (copy & 15u) << 3;
        __nv_bfloat16 * destination = stage + token * LD + channel;
        const unsigned int kv = tile_base + token;
        if (FULL_TILE || (kv < key_value_tokens && channel < head_width)) {
            __pipeline_memcpy_async(
                destination, base + (size_t) kv * token_stride + channel, 16);
        } else {
            *reinterpret_cast<uint4 *>(destination) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// attention_ldx4 / attention_ldx4_trans / attention_mma: the ldmatrix +
// mma.sync primitives behind the BF16 flash kernel. nvcc's wmma path lowers
// generic-space fragment loads to scalar loads (no LDSM), which leaves the
// tensor pipe idle; explicit ldmatrix restores 16-bytes-per-lane fragment
// loads. mma.m16n8k16 drives the same HMMA.16816 hardware ops as wmma
// m16n16k16 (identical per-element FMA order), so numerics stay in the
// declared kernel class. Register mappings below are the architected
// sm_80+ fragment layouts, verified by a basis-product calibration probe.
__device__ __forceinline__ unsigned int attention_shared_address(const void * pointer) {
    return (unsigned int) __cvta_generic_to_shared(pointer);
}

__device__ __forceinline__ void attention_ldx4(
        unsigned int address,
        unsigned int & r0, unsigned int & r1, unsigned int & r2, unsigned int & r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(address));
}

__device__ __forceinline__ void attention_ldx4_trans(
        unsigned int address,
        unsigned int & r0, unsigned int & r1, unsigned int & r2, unsigned int & r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(address));
}

__device__ __forceinline__ void attention_mma(
        float * c,
        const unsigned int * a,
        unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BF16 attention retains F32 accumulators and unnormalized BF16 probabilities.
// The native memory-efficient attention contract uses forward 128-token panels.
// Scale and log2(e) multiplication retain separate F32 rounding boundaries.
// Each 32-column group uses a quad reduction before ordered row accumulation.
// One 512-thread block owns 32 query rows and 128 padded channels.
// K and V share their panel because the score product completes before V loads.
// O spills into dead Q/S storage and the shared footprint is 69504 bytes.
extern "C" __global__ void __launch_bounds__(512, 1) attention_native_bf16_f32(
        const float * query,
        const unsigned short * key,
        const unsigned short * value,
        const float * key_bias,
        float * output,
        unsigned int query_heads,
        unsigned int key_value_heads,
        unsigned int query_tokens,
        unsigned int key_value_tokens,
        unsigned int sequences,
        unsigned int head_width,
        float scale, unsigned int window) {
    const unsigned int W = 128u;
    const unsigned int BM = 32u;
    const unsigned int BN = 128u;
    const unsigned int QLD = W + 8u;  // bf16 lds, multiple of 8
    const unsigned int KLD = W + 8u;
    const unsigned int VLD = W + 8u;
    const unsigned int SLD = BN + 4u; // f32 ld, multiple of 4
    const unsigned int PLD = BN + 8u; // bf16 ld, multiple of 8
    const unsigned int OLD = W + 4u;  // f32 ld, multiple of 4
    const unsigned int row_tile = blockIdx.x;
    const unsigned int query_head = blockIdx.y;
    const unsigned int sequence = blockIdx.z;
    if (sequence >= sequences || query_head >= query_heads) {
        return;
    }
    const unsigned int key_value_head = query_head / (query_heads / key_value_heads);
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;

    extern __shared__ unsigned char attention_shared[];
    __nv_bfloat16 * k_tile = (__nv_bfloat16 *) attention_shared;    // [BN][KLD]
    __nv_bfloat16 * v_tile = k_tile;                // [BN][VLD]
    unsigned char * qs_region = (unsigned char *) (v_tile + BN * VLD);
    __nv_bfloat16 * q_tile = (__nv_bfloat16 *) qs_region;           // [BM][QLD]
    float * s_tile = (float *) (q_tile + BM * QLD);                 // [BM][SLD]
    // O spill scratch (final store only) aliases Q+S: Q lives only until
    // the fragment preload and S is dead once P is written.
    float * o_tile = (float *) qs_region;                           // [BM][OLD]
    __nv_bfloat16 * p_tile = (__nv_bfloat16 *) (s_tile + BM * SLD); // [BM][PLD]
    float * alpha_row = (float *) (p_tile + BM * PLD);              // [BM]
    float * maximum_row = alpha_row + BM;                           // [BM]
    float * sum_row = maximum_row + BM;                             // [BM]

    const unsigned int row_base = row_tile * BM;
    for (unsigned int index = threadIdx.x; index < BM * W; index += blockDim.x) {
        const unsigned int row = index >> 7;
        const unsigned int channel = index & 127u;
        const unsigned int token = row_base + row;
        q_tile[row * QLD + channel] = __float2bfloat16(token < query_tokens && channel < head_width
            ? query[((sequence * query_tokens + token) * query_heads + query_head) * head_width + channel]
            : 0.0f);
    }
    for (unsigned int index = threadIdx.x; index < BM; index += blockDim.x) {
        maximum_row[index] = -3.402823466e+38F;
        sum_row[index] = 0.0f;
    }

    // Each warp owns a 16-by-16 score and output tile. Fragment g is the row
    // within the 8-row group, t = the lane's element pair.
    const unsigned int s_row0 = (warp & 1u) * 16u;
    const unsigned int s_column0 = (warp >> 1) * 16u;
    const unsigned int o_column_base = (warp >> 1) * 16u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;
    // ldmatrix lane->address roles (16x16 operand = four 8x8 tiles).
    const unsigned int a_row = (lane & 7u) + ((lane >> 3u) & 1u) * 8u;  // tiles: row-halves first
    const unsigned int a_col = (lane >> 4u) * 8u;
    const unsigned int bk_row = (lane & 7u) + (lane >> 4u) * 8u;        // tiles: column-halves first
    const unsigned int bk_col = ((lane >> 3u) & 1u) * 8u;

    // O accumulators: two 16x8 column tiles, register-resident across the
    // whole stream; element rows are architected (g and g+8).
    float weighted[2][4];
    for (unsigned int tile = 0; tile < 2u; ++tile) {
        for (unsigned int element = 0; element < 4u; ++element) {
            weighted[tile][element] = 0.0f;
        }
    }
    __syncthreads();

    // Q fragments are panel-invariant: load the warp's score-row strip once
    // (q_tile is dead afterwards; the O spill scratch overlays it).
    unsigned int q_frag[8][4];
    for (unsigned int k = 0; k < 8u; ++k) {
        attention_ldx4(
            attention_shared_address(q_tile + (s_row0 + a_row) * QLD + k * 16u + a_col),
            q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3]);
    }
    __syncthreads();

    // K/V pointers start at the sequence and KV head.
    const unsigned int kv_token_stride = key_value_heads * head_width;
    const unsigned short * key_base = key +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;
    const unsigned short * value_base = value +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;
    for (unsigned int tile_base = 0; tile_base < key_value_tokens; tile_base += BN) {
        __syncthreads();
        attention_bf16_stage_rows(key_base, k_tile, tile_base, key_value_tokens, kv_token_stride, head_width, BN);
        __pipeline_commit();
        __pipeline_wait_prior(0);
        __syncthreads();
        const __nv_bfloat16 * k_stage = k_tile;
        {
            // S tile: two n-halves of the warp's 16x16 score tile.
            float scores[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const __nv_bfloat16 * k_rows = k_stage + (s_column0 + bk_row) * KLD + bk_col;
            for (unsigned int k = 0; k < 8u; ++k) {
                unsigned int b0, b1, b2, b3;
                attention_ldx4(
                    attention_shared_address(k_rows + k * 16u), b0, b1, b2, b3);
                attention_mma(scores[0], q_frag[k], b0, b1);
                attention_mma(scores[1], q_frag[k], b2, b3);
            }
            float * s_low = s_tile + (s_row0 + g) * SLD + s_column0 + 2u * t;
            float * s_high = s_tile + (s_row0 + 8u + g) * SLD + s_column0 + 2u * t;
            *(float2 *) s_low = make_float2(scores[0][0], scores[0][1]);
            *(float2 *) s_high = make_float2(scores[0][2], scores[0][3]);
            *(float2 *) (s_low + 8u) = make_float2(scores[1][0], scores[1][1]);
            *(float2 *) (s_high + 8u) = make_float2(scores[1][2], scores[1][3]);
        }
        // K is dead after scores and shares storage with this panel's V.
        __syncthreads();
        attention_bf16_stage_rows(value_base, v_tile, tile_base, key_value_tokens, kv_token_stride, head_width, BN);
        __pipeline_commit();
        // Sixteen lanes per row preserve the native four-quad reduction order.
        {
            const unsigned int row = threadIdx.x >> 4;
            const unsigned int part = threadIdx.x & 15u;
            const unsigned int remaining = key_value_tokens - tile_base;
            const unsigned int valid = remaining < BN ? remaining : BN;
            // One shared read per column: the scaled scores stay in
            // registers across the max and probability passes.
            const float log2e = 1.4426950408889634074f;
            float scaled[8];
            for (unsigned int i = 0; i < 8u; ++i) {
                const unsigned int key_token = tile_base + (part / 4u) * 32u + (part % 4u) * 2u + (i % 2u) + 8u * (i / 2u);
                const float score = __fmul_rn(s_tile[row * SLD + (part / 4u) * 32u + (part % 4u) * 2u + (i % 2u) + 8u * (i / 2u)], scale) +
                    (key_bias != nullptr && key_token < key_value_tokens ? key_bias[key_token] : 0.0f);
                // A bidirectional window has an inclusive radius. Preserve the
                // original 128-key panel boundaries for every query.
                const unsigned int query_token = row_base + row;
                const unsigned int distance = max(query_token, key_token) - min(query_token, key_token);
                scaled[i] = window && distance > window / 2u ? -INFINITY : __fmul_rn(score, log2e);
            }
            float local_maximum = -3.402823466e+38F;
            for (unsigned int i = 0; i < 8u; ++i) {
                if ((part / 4u) * 32u + (part % 4u) * 2u + (i % 2u) + 8u * (i / 2u) < valid) {
                    local_maximum = fmaxf(local_maximum, scaled[i]);
                }
            }
            local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffffu, local_maximum, 1));
            local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffffu, local_maximum, 2));
            local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffffu, local_maximum, 4));
            local_maximum = fmaxf(local_maximum, __shfl_xor_sync(0xffffffffu, local_maximum, 8));
            const float next_maximum = fmaxf(maximum_row[row], local_maximum);
            const float alpha = __nv_exp2f(maximum_row[row] - next_maximum);
            float local_sum = 0.0f;
            for (unsigned int i = 0; i < 8u; ++i) {
                const float probability = (part / 4u) * 32u + (part % 4u) * 2u + (i % 2u) + 8u * (i / 2u) < valid
                    ? __nv_exp2f(scaled[i] - next_maximum)
                    : 0.0f;
                p_tile[row * PLD + (part / 4u) * 32u + (part % 4u) * 2u + (i % 2u) + 8u * (i / 2u)] = __float2bfloat16(probability);
                local_sum += probability;
            }
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1);
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2);
            const float second_group = __shfl_sync(0xffffffffu, local_sum, (threadIdx.x & 16u) + 4u);
            const float third_group = __shfl_sync(0xffffffffu, local_sum, (threadIdx.x & 16u) + 8u);
            const float fourth_group = __shfl_sync(0xffffffffu, local_sum, (threadIdx.x & 16u) + 12u);
            __syncwarp();
            if (part == 0) {
                maximum_row[row] = next_maximum;
                sum_row[row] = __fmul_rn(sum_row[row], alpha) + local_sum;
                sum_row[row] += second_group;
                sum_row[row] += third_group;
                sum_row[row] += fourth_group;
                alpha_row[row] = alpha;
            }
        }
        // V, P and row statistics must be published before the value product.
        __pipeline_wait_prior(0);
        __syncthreads();

        {
            // Register-resident rescale: each accumulator element's row is
            // architected (g in the low half, g+8 in the high), so the
            // running-max correction is a plain multiply. Steady-state
            // panels carry alpha == 1 exactly and x*1.0f is exact.
            const float alpha_low = alpha_row[s_row0 + g];
            const float alpha_high = alpha_row[s_row0 + 8u + g];
            for (unsigned int tile = 0; tile < 2u; ++tile) {
                weighted[tile][0] *= alpha_low;
                weighted[tile][1] *= alpha_low;
                weighted[tile][2] *= alpha_high;
                weighted[tile][3] *= alpha_high;
            }
        }

        {
            // Value product: P fragments load once per token quarter and
            // feed both O column tiles.
            for (unsigned int k = 0; k < 8u; ++k) {
                unsigned int p_frag[4];
                attention_ldx4(
                    attention_shared_address(
                        p_tile + (s_row0 + a_row) * PLD + k * 16u + a_col),
                    p_frag[0], p_frag[1], p_frag[2], p_frag[3]);
                const __nv_bfloat16 * v_rows =
                    v_tile + (k * 16u + a_row) * VLD + o_column_base + a_col;
                unsigned int b0, b1, b2, b3;
                attention_ldx4_trans(
                    attention_shared_address(v_rows), b0, b1, b2, b3);
                attention_mma(weighted[0], p_frag, b0, b1);
                attention_mma(weighted[1], p_frag, b2, b3);

            }
        }
        // The next panel barrier protects shared K/V storage until this product completes.
    }

    for (unsigned int tile = 0; tile < 2u; ++tile) {
        const unsigned int column = o_column_base + tile * 8u + 2u * t;
        *(float2 *) (o_tile + (s_row0 + g) * OLD + column) =
            make_float2(weighted[tile][0], weighted[tile][1]);
        *(float2 *) (o_tile + (s_row0 + 8u + g) * OLD + column) =
            make_float2(weighted[tile][2], weighted[tile][3]);
    }
    __syncthreads();

    for (unsigned int index = threadIdx.x; index < BM * W; index += blockDim.x) {
        const unsigned int row = index >> 7;
        const unsigned int channel = index & 127u;
        const unsigned int token = row_base + row;
        if (token < query_tokens && channel < head_width) {
            output[((sequence * query_tokens + token) * query_heads + query_head) * head_width + channel] =
                o_tile[row * OLD + channel] * attention_row_frcp(sum_row[row]);
        }
    }
}

// BF16 attention with its scores, softmax and output in registers (attention_registers_bf16_f32): the native kernel's
// arithmetic, one BF16 m16n8k16 product a term with F32 accumulation, the scores scaled, biased and multiplied by
// log2(e) at their own F32 roundings and exponentiated in base 2, the probabilities rounded to BF16 for the value
// product and summed unrounded, and the output multiplied by the rounded inverse of its row's sum, without the native
// kernel's shared score and probability tiles. A block takes 64 query rows of one head, four warps of 16, and streams
// the native kernel's 128-key panels as two 64-key tiles of K and V through shared memory by cp.async, each load
// beside a product; Q is staged through the value tile's storage before the first. A row's running maximum is taken
// over a whole panel before its probabilities are rounded, as the native kernel takes it: taken over each 64-key tile,
// a probability was rounded against a smaller maximum wherever a panel's larger score lay in its second half, and on
// random heads at MOSS's 4118 tokens the kernels agreed to 82 dB where they agree to F32's rounding, which over a
// pass's 42 layers put 129,881 of 524,288 values of MOSS's first prediction outside the checkpoint's frozen comparison
// (moss-checkpoint-regression). A row's sum takes a panel in the native kernel's order too, its four 32-key groups
// each summed lane by lane and over the quad, then added in turn (attention_registers_group), so the two kernels'
// outputs are the same arithmetic (moss-attention: the native kernel took 28.9 ms a layer of MOSS at 12432 tokens,
// 44% of a pass).
#define ATTENTION_REGISTERS_ROWS 64u
#define ATTENTION_REGISTERS_KEYS 64u
#define ATTENTION_REGISTERS_THREADS 128u

// attention_registers_scores: a warp's 16 query rows against one 64-key tile held in tile, scaled, biased and
// multiplied by log2(e) at their own F32 roundings, the keys past the last masked, each of the lane's two rows' largest
// score taken into maximum.
template <bool FULL_NO_BIAS = false>
__device__ __forceinline__ void attention_registers_scores(
        float (&scores)[8][4],
        const unsigned int (&q_frag)[8][4],
        const __nv_bfloat16 * tile,
        unsigned int tile_base,
        unsigned int key_value_tokens,
        const float * key_bias,
        float scale,
        unsigned int bk_row,
        unsigned int bk_col,
        unsigned int t,
        float (&maximum)[2]) {
    const unsigned int LD = 128u + 8u;
    const float log2e = 1.4426950408889634074f;
#pragma unroll
    for (unsigned int column = 0; column < 8u; ++column) {
        scores[column][0] = scores[column][1] = scores[column][2] = scores[column][3] = 0.0f;
    }
#pragma unroll
    for (unsigned int pair = 0; pair < 4u; ++pair) {
        const __nv_bfloat16 * k_rows = tile + (pair * 16u + bk_row) * LD + bk_col;
#pragma unroll
        for (unsigned int k = 0; k < 8u; ++k) {
            unsigned int b0, b1, b2, b3;
            attention_ldx4(attention_shared_address(k_rows + k * 16u), b0, b1, b2, b3);
            attention_mma(scores[2u * pair], q_frag[k], b0, b1);
            attention_mma(scores[2u * pair + 1u], q_frag[k], b2, b3);
        }
    }
    if (FULL_NO_BIAS) {
#pragma unroll
        for (unsigned int column = 0; column < 8u; ++column) {
#pragma unroll
            for (unsigned int element = 0; element < 4u; ++element) {
                const float scaled = __fmul_rn(__fmul_rn(scores[column][element], scale), log2e);
                scores[column][element] = scaled;
                maximum[element >> 1] = fmaxf(maximum[element >> 1], scaled);
            }
        }
        return;
    }
#pragma unroll
    for (unsigned int column = 0; column < 8u; ++column) {
#pragma unroll
        for (unsigned int element = 0; element < 4u; ++element) {
            const unsigned int half = element / 2u;
            const unsigned int key_token = tile_base + column * 8u + 2u * t + element % 2u;
            const bool held = key_token < key_value_tokens;
            const float score = __fmul_rn(scores[column][element], scale) +
                (key_bias != nullptr && held ? key_bias[key_token] : 0.0f);
            const float scaled = __fmul_rn(score, log2e);
            scores[column][element] = held ? scaled : -INFINITY;
            if (held) {
                maximum[half] = fmaxf(maximum[half], scaled);
            }
        }
    }
}

// attention_registers_probabilities: a tile's scores exponentiated in base 2 against their rows' running maximum.
template <bool FULL_TILE = false>
__device__ __forceinline__ void attention_registers_probabilities(float (&scores)[8][4], const float (&maximum)[2]) {
#pragma unroll
    for (unsigned int column = 0; column < 8u; ++column) {
#pragma unroll
        for (unsigned int element = 0; element < 4u; ++element) {
            const float score = scores[column][element];
            scores[column][element] = (!FULL_TILE && score == -INFINITY) ? 0.0f : __nv_exp2f(score - maximum[element >> 1]);
        }
    }
}

// attention_registers_group: one of a row's 32-key groups of a panel summed as the native kernel sums it, unrounded:
// the lane's eight probabilities of the group in its order (a column's two keys, then the next column's), then the
// quad's four lanes, each pair first. The lane holds keys column * 8 + 2t and the next of the tile, so columns first to
// first + 3 are the native kernel's group of 32 keys, part t of it.
__device__ __forceinline__ float attention_registers_group(
        const float (&probabilities)[8][4], unsigned int first, unsigned int half) {
    float group = 0.0f;
#pragma unroll
    for (unsigned int column = 0; column < 4u; ++column) {
        group += probabilities[first + column][2u * half];
        group += probabilities[first + column][2u * half + 1u];
    }
    group += __shfl_xor_sync(0xffffffffu, group, 1);
    group += __shfl_xor_sync(0xffffffffu, group, 2);
    return group;
}

// attention_registers_values: a tile's probabilities, rounded to BF16 as the native kernel's P, times the 64 values
// held in tile, accumulated into the warp's output.
__device__ __forceinline__ void attention_registers_values(
        float (&weighted)[16][4], const float (&probabilities)[8][4], const __nv_bfloat16 * tile,
        unsigned int a_row, unsigned int a_col) {
    const unsigned int LD = 128u + 8u;
#pragma unroll
    for (unsigned int step = 0; step < 4u; ++step) {
        // Two score accumulators are the A fragment of 16 keys.
        unsigned int p_frag[4];
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(probabilities[2u * step][0], probabilities[2u * step][1]);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(probabilities[2u * step][2], probabilities[2u * step][3]);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(probabilities[2u * step + 1u][0], probabilities[2u * step + 1u][1]);
        const __nv_bfloat162 p3 = __floats2bfloat162_rn(probabilities[2u * step + 1u][2], probabilities[2u * step + 1u][3]);
        p_frag[0] = *reinterpret_cast<const unsigned int *>(&p0);
        p_frag[1] = *reinterpret_cast<const unsigned int *>(&p1);
        p_frag[2] = *reinterpret_cast<const unsigned int *>(&p2);
        p_frag[3] = *reinterpret_cast<const unsigned int *>(&p3);
        const __nv_bfloat16 * v_rows = tile + (step * 16u + a_row) * LD + a_col;
#pragma unroll
        for (unsigned int column = 0; column < 8u; ++column) {
            unsigned int b0, b1, b2, b3;
            attention_ldx4_trans(attention_shared_address(v_rows + column * 16u), b0, b1, b2, b3);
            attention_mma(weighted[2u * column], p_frag, b0, b1);
            attention_mma(weighted[2u * column + 1u], p_frag, b2, b3);
        }
    }
}
extern "C" __global__ void __launch_bounds__(ATTENTION_REGISTERS_THREADS) attention_registers_bf16_f32(
        const float * query,
        const unsigned short * key,
        const unsigned short * value,
        const float * key_bias,
        float * output,
        unsigned int query_heads,
        unsigned int key_value_heads,
        unsigned int query_tokens,
        unsigned int key_value_tokens,
        unsigned int sequences,
        unsigned int head_width,
        float scale) {
    const unsigned int W = 128u;
    const unsigned int BM = ATTENTION_REGISTERS_ROWS;
    const unsigned int BN = ATTENTION_REGISTERS_KEYS;
    const unsigned int LD = W + 8u;  // bf16 lds, multiple of 8
    const unsigned int row_tile = blockIdx.x;
    const unsigned int query_head = blockIdx.y;
    const unsigned int sequence = blockIdx.z;
    if (sequence >= sequences || query_head >= query_heads) {
        return;
    }
    const unsigned int key_value_head = query_head / (query_heads / key_value_heads);
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;

    extern __shared__ unsigned char attention_registers_shared[];
    __nv_bfloat16 * k_tile = (__nv_bfloat16 *) attention_registers_shared;  // [BN][LD]
    __nv_bfloat16 * v_tile = k_tile + BN * LD;                               // [BN][LD]
    __nv_bfloat16 * q_tile = v_tile;                                         // [BM][LD], dead before the first V

    const unsigned int row_base = row_tile * BM;
    for (unsigned int index = threadIdx.x; index < BM * W; index += blockDim.x) {
        const unsigned int row = index >> 7;
        const unsigned int channel = index & 127u;
        const unsigned int token = row_base + row;
        q_tile[row * LD + channel] = __float2bfloat16(token < query_tokens && channel < head_width
            ? query[((sequence * query_tokens + token) * query_heads + query_head) * head_width + channel]
            : 0.0f);
    }
    __syncthreads();

    // ldmatrix lane->address roles, as attention_native_bf16_f32 takes them.
    const unsigned int a_row = (lane & 7u) + ((lane >> 3u) & 1u) * 8u;
    const unsigned int a_col = (lane >> 4u) * 8u;
    const unsigned int bk_row = (lane & 7u) + (lane >> 4u) * 8u;
    const unsigned int bk_col = ((lane >> 3u) & 1u) * 8u;
    unsigned int q_frag[8][4];
#pragma unroll
    for (unsigned int k = 0; k < 8u; ++k) {
        attention_ldx4(
            attention_shared_address(q_tile + (warp * 16u + a_row) * LD + k * 16u + a_col),
            q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3]);
    }
    __syncthreads();

    const unsigned int kv_token_stride = key_value_heads * head_width;
    const unsigned short * key_base = key +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;
    const unsigned short * value_base = value +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;

    float weighted[16][4];
#pragma unroll
    for (unsigned int tile = 0; tile < 16u; ++tile) {
        weighted[tile][0] = weighted[tile][1] = weighted[tile][2] = weighted[tile][3] = 0.0f;
    }
    float maximum[2] = {-3.402823466e+38F, -3.402823466e+38F};
    float sum[2] = {0.0f, 0.0f};

    // A panel is the native kernel's 128 keys, two 64-key tiles: its rows' maximum is taken over both before any
    // probability is rounded, as the native kernel and PyTorch's memory-efficient attention take theirs. The two shared
    // tiles serve in turn: the panel's first keys in k_tile, its second in v_tile, its first values in k_tile once its
    // scores are taken, its second in v_tile, and the next panel's first keys in k_tile during the second product.
    const bool full_width = head_width == W;
    const bool no_bias = key_bias == nullptr;
    attention_bf16_stage_rows(key_base, k_tile, 0u, key_value_tokens, kv_token_stride, head_width, BN);
    __pipeline_commit();
    for (unsigned int panel = 0; panel < key_value_tokens; panel += 2u * BN) {
        const bool full_panel = panel + 2u * BN <= key_value_tokens;
        const bool second = full_panel || panel + BN < key_value_tokens;
        // The first key tile is in, and every warp finished the last panel's products, so v_tile is free.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (full_panel && full_width) {
            attention_bf16_stage_rows<true>(key_base, v_tile, panel + BN, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        } else if (second) {
            attention_bf16_stage_rows<false>(key_base, v_tile, panel + BN, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        }
        float first[8][4], following[8][4];
        float panel_maximum[2] = {-3.402823466e+38F, -3.402823466e+38F};
        if (full_panel && no_bias) {
            attention_registers_scores<true>(first, q_frag, k_tile, panel, key_value_tokens, key_bias, scale, bk_row, bk_col, t, panel_maximum);
        } else {
            attention_registers_scores<false>(first, q_frag, k_tile, panel, key_value_tokens, key_bias, scale, bk_row, bk_col, t, panel_maximum);
        }

        // The second key tile is in, and every warp finished its scores against k_tile, so the first values may load.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (full_panel && full_width) {
            attention_bf16_stage_rows<true>(value_base, k_tile, panel, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        } else {
            attention_bf16_stage_rows<false>(value_base, k_tile, panel, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        }
        if (full_panel && no_bias) {
            attention_registers_scores<true>(following, q_frag, v_tile, panel + BN, key_value_tokens, key_bias, scale, bk_row, bk_col, t, panel_maximum);
        } else if (second) {
            attention_registers_scores<false>(following, q_frag, v_tile, panel + BN, key_value_tokens, key_bias, scale, bk_row, bk_col, t, panel_maximum);
        }

        // Each of the lane's two rows' running maximum over its quad and the panel.
        float alpha[2];
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            panel_maximum[half] = fmaxf(panel_maximum[half], __shfl_xor_sync(0xffffffffu, panel_maximum[half], 1));
            panel_maximum[half] = fmaxf(panel_maximum[half], __shfl_xor_sync(0xffffffffu, panel_maximum[half], 2));
            const float next = fmaxf(maximum[half], panel_maximum[half]);
            alpha[half] = __nv_exp2f(maximum[half] - next);
            maximum[half] = next;
        }
#pragma unroll
        for (unsigned int tile = 0; tile < 16u; ++tile) {
            weighted[tile][0] *= alpha[0];
            weighted[tile][1] *= alpha[0];
            weighted[tile][2] *= alpha[1];
            weighted[tile][3] *= alpha[1];
        }
        if (full_panel) {
            attention_registers_probabilities<true>(first, maximum);
        } else {
            attention_registers_probabilities<false>(first, maximum);
        }
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            const float group0 = attention_registers_group(first, 0u, half);
            const float group1 = attention_registers_group(first, 4u, half);
            sum[half] = __fmul_rn(sum[half], alpha[half]) + group0;
            sum[half] += group1;
        }

        // The first values are in, and every warp finished its scores against v_tile, so the second values may load.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (full_panel && full_width) {
            attention_bf16_stage_rows<true>(value_base, v_tile, panel + BN, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        } else if (second) {
            attention_bf16_stage_rows<false>(value_base, v_tile, panel + BN, key_value_tokens, kv_token_stride, head_width, BN);
            __pipeline_commit();
        }
        attention_registers_values(weighted, first, k_tile, a_row, a_col);
        if (second) {
            if (full_panel) {
                attention_registers_probabilities<true>(following, maximum);
            } else {
                attention_registers_probabilities<false>(following, maximum);
            }
#pragma unroll
            for (unsigned int half = 0; half < 2u; ++half) {
                const float group2 = attention_registers_group(following, 0u, half);
                const float group3 = attention_registers_group(following, 4u, half);
                sum[half] += group2;
                sum[half] += group3;
            }
            // The second values are in, and every warp finished its product with k_tile, so the next keys may load.
            __pipeline_wait_prior(0);
            __syncthreads();
            if (panel + 2u * BN < key_value_tokens) {
                if (panel + 3u * BN <= key_value_tokens && full_width) {
                    attention_bf16_stage_rows<true>(key_base, k_tile, panel + 2u * BN, key_value_tokens, kv_token_stride, head_width, BN);
                } else {
                    attention_bf16_stage_rows<false>(key_base, k_tile, panel + 2u * BN, key_value_tokens, kv_token_stride, head_width, BN);
                }
                __pipeline_commit();
            }
            attention_registers_values(weighted, following, v_tile, a_row, a_col);
        }
    }

#pragma unroll
    for (unsigned int half = 0; half < 2u; ++half) {
        const unsigned int token = row_base + warp * 16u + g + 8u * half;
        if (token >= query_tokens) {
            continue;
        }
        const float inverse = attention_row_frcp(sum[half]);
        float * out = output + ((sequence * query_tokens + token) * query_heads + query_head) * head_width + 2u * t;
#pragma unroll
        for (unsigned int tile = 0; tile < 16u; ++tile) {
            if (tile * 8u + 2u * t < head_width) {
                *reinterpret_cast<float2 *>(out + tile * 8u) =
                    make_float2(weighted[tile][2u * half] * inverse, weighted[tile][2u * half + 1u] * inverse);
            }
        }
    }
}

// attention_bf16_stage_swizzled copies one 64x128 BF16 tile into a 16-byte
// XOR-swizzled shared layout (LD=128, 16384 bytes/tile) so two tiles fit in
// 32768 bytes (allowing 3 blocks/SM on 100 KB SM89 shared memory) with zero
// ldmatrix bank conflicts.
template <bool FULL_TILE = false>
__device__ __forceinline__ void attention_bf16_stage_swizzled(
        const unsigned short * base,
        __nv_bfloat16 * stage,
        unsigned int tile_base,
        unsigned int key_value_tokens,
        unsigned int token_stride,
        unsigned int head_width) {
    const unsigned int copies = 64u * 16u;
#pragma unroll
    for (unsigned int copy = threadIdx.x; copy < copies; copy += 128u) {
        const unsigned int token = copy >> 4;
        const unsigned int chunk = copy & 15u;
        const unsigned int channel = chunk << 3;
        __nv_bfloat16 * destination = stage + (token << 7) + ((chunk ^ (token & 7u)) << 3);
        const unsigned int kv = tile_base + token;
        if (FULL_TILE || (kv < key_value_tokens && channel < head_width)) {
            __pipeline_memcpy_async(
                destination, base + (size_t) kv * token_stride + channel, 16);
        } else {
            *reinterpret_cast<uint4 *>(destination) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// attention_flash_bf16_f32: 64-key online-softmax BF16 FlashAttention-2 for
// 128-channel heads (non-native storage-rounded attention such as Wan 2.1).
// Eliminates the second 64-key score tile in registers and uses XOR-swizzled
// 32 KiB shared memory so SM89 sustains 3 blocks/SM (12 warps/SM).
extern "C" __global__ void __launch_bounds__(128, 3) attention_flash_bf16_f32(
        const float * query,
        const unsigned short * key,
        const unsigned short * value,
        const float * key_bias,
        float * output,
        const float * add_in,
        unsigned short * output_bf16,
        unsigned int query_heads,
        unsigned int key_value_heads,
        unsigned int query_tokens,
        unsigned int key_value_tokens,
        unsigned int sequences,
        unsigned int head_width,
        float scale) {
    const unsigned int BM = 64u;
    const unsigned int BN = 64u;
    const unsigned int row_tile = blockIdx.x;
    const unsigned int query_head = blockIdx.y;
    const unsigned int sequence = blockIdx.z;
    if (sequence >= sequences || query_head >= query_heads) {
        return;
    }
    const unsigned int key_value_head = query_head / (query_heads / key_value_heads);
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int g = lane >> 2;
    const unsigned int t = lane & 3u;

    extern __shared__ unsigned char attention_flash_bf16_shared[];
    __nv_bfloat16 * k_tile = (__nv_bfloat16 *) attention_flash_bf16_shared; // [64][128] = 16 KiB
    __nv_bfloat16 * v_tile = k_tile + BN * 128u;                            // [64][128] = 16 KiB
    __nv_bfloat16 * q_tile = v_tile;                                        // [64][128], dead before first V

    const unsigned int row_base = row_tile * BM;
    for (unsigned int index = threadIdx.x; index < BM * 128u; index += 128u) {
        const unsigned int row = index >> 7;
        const unsigned int channel = index & 127u;
        const unsigned int chunk = channel >> 3;
        const unsigned int swizzled = ((chunk ^ (row & 7u)) << 3) | (channel & 7u);
        const unsigned int token = row_base + row;
        q_tile[(row << 7) + swizzled] = __float2bfloat16(token < query_tokens && channel < head_width
            ? query[((sequence * query_tokens + token) * query_heads + query_head) * head_width + channel]
            : 0.0f);
    }
    __syncthreads();

    const unsigned int a_row = (lane & 7u) + ((lane >> 3u) & 1u) * 8u;
    const unsigned int a_chunk = (lane >> 4u);
    const unsigned int bk_row = (lane & 7u) + (lane >> 4u) * 8u;
    const unsigned int bk_chunk = (lane >> 3u) & 1u;
    unsigned int q_frag[8][4];
    const unsigned int q_row = warp * 16u + a_row;
#pragma unroll
    for (unsigned int k = 0; k < 8u; ++k) {
        const unsigned int chunk = (k << 1) + a_chunk;
        attention_ldx4(
            attention_shared_address(q_tile + (q_row << 7) + ((chunk ^ (q_row & 7u)) << 3)),
            q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3]);
    }
    __syncthreads();

    const unsigned int kv_token_stride = key_value_heads * head_width;
    const unsigned short * key_base = key +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;
    const unsigned short * value_base = value +
        sequence * key_value_tokens * kv_token_stride + key_value_head * head_width;

    float weighted[16][4];
#pragma unroll
    for (unsigned int tile = 0; tile < 16u; ++tile) {
        weighted[tile][0] = weighted[tile][1] = weighted[tile][2] = weighted[tile][3] = 0.0f;
    }
    float maximum[2] = {-3.402823466e+38F, -3.402823466e+38F};
    float sum[2] = {0.0f, 0.0f};
    const float scale_log2e = scale * 1.4426950408889634074f;
    const bool full_width = head_width == 128u;
    const bool no_bias = key_bias == nullptr;

    if (BN <= key_value_tokens && full_width) {
        attention_bf16_stage_swizzled<true>(key_base, k_tile, 0u, key_value_tokens, kv_token_stride, head_width);
    } else {
        attention_bf16_stage_swizzled<false>(key_base, k_tile, 0u, key_value_tokens, kv_token_stride, head_width);
    }
    __pipeline_commit();

    for (unsigned int tile_base = 0; tile_base < key_value_tokens; tile_base += BN) {
        const bool full_tile = tile_base + BN <= key_value_tokens;
        __pipeline_wait_prior(0);
        __syncthreads();
        if (full_tile && full_width) {
            attention_bf16_stage_swizzled<true>(value_base, v_tile, tile_base, key_value_tokens, kv_token_stride, head_width);
        } else {
            attention_bf16_stage_swizzled<false>(value_base, v_tile, tile_base, key_value_tokens, kv_token_stride, head_width);
        }
        __pipeline_commit();

        float scores[8][4];
#pragma unroll
        for (unsigned int column = 0; column < 8u; ++column) {
            scores[column][0] = scores[column][1] = scores[column][2] = scores[column][3] = 0.0f;
        }
        const unsigned int bk_row_xor = bk_row & 7u;
        const __nv_bfloat16 * k_row_base = k_tile + (bk_row << 7);
#pragma unroll
        for (unsigned int k = 0; k < 8u; ++k) {
            const unsigned int chunk = (k << 1) + bk_chunk;
            const __nv_bfloat16 * k_col_ptr = k_row_base + ((chunk ^ bk_row_xor) << 3);
            unsigned int b0, b1, b2, b3;
            unsigned int nb0, nb1, nb2, nb3;
            attention_ldx4(attention_shared_address(k_col_ptr), b0, b1, b2, b3);
#pragma unroll
            for (unsigned int pair = 0; pair < 4u; ++pair) {
                if (pair + 1u < 4u) {
                    attention_ldx4(attention_shared_address(k_col_ptr + ((pair + 1u) << 11)), nb0, nb1, nb2, nb3);
                }
                attention_mma(scores[2u * pair], q_frag[k], b0, b1);
                attention_mma(scores[2u * pair + 1u], q_frag[k], b2, b3);
                b0 = nb0;
                b1 = nb1;
                b2 = nb2;
                b3 = nb3;
            }
        }

        const bool fast_softmax = full_tile && no_bias;
        float tile_max[2] = {-3.402823466e+38F, -3.402823466e+38F};
        if (fast_softmax) {
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
                tile_max[0] = fmaxf(tile_max[0], fmaxf(scores[column][0], scores[column][1]));
                tile_max[1] = fmaxf(tile_max[1], fmaxf(scores[column][2], scores[column][3]));
            }
            tile_max[0] *= scale_log2e;
            tile_max[1] *= scale_log2e;
        } else {
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
#pragma unroll
                for (unsigned int e = 0; e < 4u; ++e) {
                    const unsigned int key_token = tile_base + column * 8u + 2u * t + (e & 1u);
                    const bool held = key_token < key_value_tokens;
                    const float s = held
                        ? (scores[column][e] * scale + (key_bias != nullptr ? key_bias[key_token] : 0.0f)) * 1.4426950408889634074f
                        : -INFINITY;
                    scores[column][e] = s;
                    if (held) {
                        tile_max[e >> 1] = fmaxf(tile_max[e >> 1], s);
                    }
                }
            }
        }

        float alpha[2];
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 1));
            tile_max[half] = fmaxf(tile_max[half], __shfl_xor_sync(0xffffffffu, tile_max[half], 2));
            const float next = fmaxf(maximum[half], tile_max[half]);
            alpha[half] = __nv_exp2f(maximum[half] - next);
            maximum[half] = next;
        }
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f)) {
#pragma unroll
            for (unsigned int tile = 0; tile < 16u; ++tile) {
                weighted[tile][0] *= alpha[0];
                weighted[tile][1] *= alpha[0];
            }
        }
        if (__any_sync(0xffffffffu, alpha[1] != 1.0f)) {
#pragma unroll
            for (unsigned int tile = 0; tile < 16u; ++tile) {
                weighted[tile][2] *= alpha[1];
                weighted[tile][3] *= alpha[1];
            }
        }
        float row_sum[2] = {0.0f, 0.0f};
        if (fast_softmax) {
            const float neg_max0 = -maximum[0];
            const float neg_max1 = -maximum[1];
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
                scores[column][0] = __nv_exp2f(fmaf(scores[column][0], scale_log2e, neg_max0));
                scores[column][1] = __nv_exp2f(fmaf(scores[column][1], scale_log2e, neg_max0));
                scores[column][2] = __nv_exp2f(fmaf(scores[column][2], scale_log2e, neg_max1));
                scores[column][3] = __nv_exp2f(fmaf(scores[column][3], scale_log2e, neg_max1));
                row_sum[0] += scores[column][0] + scores[column][1];
                row_sum[1] += scores[column][2] + scores[column][3];
            }
        } else if (full_tile) {
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
                scores[column][0] = __nv_exp2f(scores[column][0] - maximum[0]);
                scores[column][1] = __nv_exp2f(scores[column][1] - maximum[0]);
                scores[column][2] = __nv_exp2f(scores[column][2] - maximum[1]);
                scores[column][3] = __nv_exp2f(scores[column][3] - maximum[1]);
                row_sum[0] += scores[column][0] + scores[column][1];
                row_sum[1] += scores[column][2] + scores[column][3];
            }
        } else {
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
#pragma unroll
                for (unsigned int e = 0; e < 4u; ++e) {
                    const float p = scores[column][e] == -INFINITY ? 0.0f : __nv_exp2f(scores[column][e] - maximum[e >> 1]);
                    scores[column][e] = p;
                    row_sum[e >> 1] += p;
                }
            }
        }
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            row_sum[half] += __shfl_xor_sync(0xffffffffu, row_sum[half], 1);
            row_sum[half] += __shfl_xor_sync(0xffffffffu, row_sum[half], 2);
            sum[half] = sum[half] * alpha[half] + row_sum[half];
        }

        __pipeline_wait_prior(0);
        __syncthreads();
        if (tile_base + BN < key_value_tokens) {
            if (tile_base + 2u * BN <= key_value_tokens && full_width) {
                attention_bf16_stage_swizzled<true>(key_base, k_tile, tile_base + BN, key_value_tokens, kv_token_stride, head_width);
            } else {
                attention_bf16_stage_swizzled<false>(key_base, k_tile, tile_base + BN, key_value_tokens, kv_token_stride, head_width);
            }
            __pipeline_commit();
        }
        const unsigned int a_row_xor = a_row & 7u;
        const __nv_bfloat16 * v_row_base = v_tile + (a_row << 7);
#pragma unroll
        for (unsigned int step = 0; step < 4u; ++step) {
            unsigned int p_frag[4];
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(scores[2u * step][0], scores[2u * step][1]);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(scores[2u * step][2], scores[2u * step][3]);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(scores[2u * step + 1u][0], scores[2u * step + 1u][1]);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(scores[2u * step + 1u][2], scores[2u * step + 1u][3]);
            p_frag[0] = *reinterpret_cast<const unsigned int *>(&p0);
            p_frag[1] = *reinterpret_cast<const unsigned int *>(&p1);
            p_frag[2] = *reinterpret_cast<const unsigned int *>(&p2);
            p_frag[3] = *reinterpret_cast<const unsigned int *>(&p3);
            const __nv_bfloat16 * v_step_ptr = v_row_base + (step << 11);
            unsigned int b0, b1, b2, b3;
            unsigned int nb0, nb1, nb2, nb3;
            attention_ldx4_trans(attention_shared_address(v_step_ptr + ((a_chunk ^ a_row_xor) << 3)), b0, b1, b2, b3);
#pragma unroll
            for (unsigned int column = 0; column < 8u; ++column) {
                if (column + 1u < 8u) {
                    const unsigned int nchunk = ((column + 1u) << 1) + a_chunk;
                    attention_ldx4_trans(attention_shared_address(v_step_ptr + ((nchunk ^ a_row_xor) << 3)), nb0, nb1, nb2, nb3);
                }
                attention_mma(weighted[2u * column], p_frag, b0, b1);
                attention_mma(weighted[2u * column + 1u], p_frag, b2, b3);
                b0 = nb0;
                b1 = nb1;
                b2 = nb2;
                b3 = nb3;
            }
        }
    }

#pragma unroll
    for (unsigned int half = 0; half < 2u; ++half) {
        const unsigned int token = row_base + warp * 16u + g + 8u * half;
        if (token >= query_tokens) {
            continue;
        }
        const float inverse = attention_row_frcp(sum[half]);
        const size_t base = ((size_t) (sequence * query_tokens + token) * query_heads + query_head) * head_width + 2u * t;
        const float * add = add_in != nullptr ? add_in + base : nullptr;
        if (output_bf16 != nullptr) {
            unsigned short * out = output_bf16 + base;
#pragma unroll
            for (unsigned int tile = 0; tile < 16u; ++tile) {
                if (tile * 8u + 2u * t < head_width) {
                    float v0 = weighted[tile][2u * half] * inverse;
                    float v1 = weighted[tile][2u * half + 1u] * inverse;
                    if (add != nullptr) {
                        const float2 prev = *reinterpret_cast<const float2 *>(add + tile * 8u);
                        v0 += prev.x;
                        v1 += prev.y;
                    }
                    const __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
                    *reinterpret_cast<unsigned int *>(out + tile * 8u) = *reinterpret_cast<const unsigned int *>(&packed);
                }
            }
        } else {
            float * out = output + base;
#pragma unroll
            for (unsigned int tile = 0; tile < 16u; ++tile) {
                if (tile * 8u + 2u * t < head_width) {
                    float v0 = weighted[tile][2u * half] * inverse;
                    float v1 = weighted[tile][2u * half + 1u] * inverse;
                    if (add != nullptr) {
                        const float2 prev = *reinterpret_cast<const float2 *>(add + tile * 8u);
                        v0 += prev.x;
                        v1 += prev.y;
                    }
                    *reinterpret_cast<float2 *>(out + tile * 8u) = make_float2(v0, v1);
                }
            }
        }
    }
}

// Dense prompt attention on tensor cores (attention_flash_<width>_f32): a block takes 64 rows of one sequence's
// key/value head, a row being a query token and one of the group's query heads (token-major, so a group's heads
// share every key and value tile), four warps of 16 rows. Key and value tiles of ATTENTION_FLASH_KEYS(width) tokens
// copy from the f32 cache into shared memory by cp.async (the value tile during the scores, the next key tile during
// the value product); each warp keeps its queries as FP16 mma fragments, its scores and an online softmax in
// registers and its output in f32 accumulators, so no score leaves the multiprocessor. Products are m16n8k16 FP16
// with f32 accumulation, each operand split into its FP16 rounding and what that rounding left (half2_remainder): a
// score is the high parts' product plus each high part with the other's remainder, three products where one was, and
// an output likewise, so the kernel differs from the strided-batched f32 path at the remainders' rounding rather than
// the operands'. Rounded once, MiniCPM5-1B's IFEval answered 37 of 55 prompts against the f32 path's 40; split, 39,
// for 1.9 to 4.5 times the f32 path's speed at 16384 tokens. The scores scale, cap and take the key
// bias as attention_online_softmax_f32 does, and a row with no key it may read writes zeros.
#define ATTENTION_FLASH_ROWS 64u
#define ATTENTION_FLASH_THREADS 128u
#define ATTENTION_FLASH_KEY_PAD 8u
#define ATTENTION_FLASH_VALUE_PAD 4u

// attention_flash_stage copies a tile of KEYS cache rows from first into shared rows of STRIDE floats; rows past the
// keys zero-fill, so a masked key's value multiplies a zero probability by zeros. A BF16 cache's rows read eight
// channels a thread and widen as they land, so its tile is the F32 cache's of the same values; the copy waits on its
// read where the F32 copy runs beside the product.
template <unsigned int WIDTH, unsigned int KEYS, unsigned int STRIDE>
__device__ __forceinline__ void attention_flash_stage(
        const __nv_bfloat16 * cache, float * tile, unsigned int first, unsigned int keys, size_t token_stride) {
    const unsigned int copies = KEYS * (WIDTH / 8u);
    for (unsigned int copy = threadIdx.x; copy < copies; copy += ATTENTION_FLASH_THREADS) {
        const unsigned int row = copy / (WIDTH / 8u);
        const unsigned int channel = (copy % (WIDTH / 8u)) * 8u;
        float4 * destination = reinterpret_cast<float4 *>(tile + row * STRIDE + channel);
        if (first + row < keys) {
            const uint4 packed = *reinterpret_cast<const uint4 *>(cache + (size_t) (first + row) * token_stride + channel);
            const __nv_bfloat162 * pairs = reinterpret_cast<const __nv_bfloat162 *>(&packed);
            const float2 a = __bfloat1622float2(pairs[0]), b = __bfloat1622float2(pairs[1]);
            const float2 c = __bfloat1622float2(pairs[2]), d = __bfloat1622float2(pairs[3]);
            destination[0] = make_float4(a.x, a.y, b.x, b.y);
            destination[1] = make_float4(c.x, c.y, d.x, d.y);
        } else {
            destination[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            destination[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

template <unsigned int WIDTH, unsigned int KEYS, unsigned int STRIDE>
__device__ __forceinline__ void attention_flash_stage(
        const float * cache, float * tile, unsigned int first, unsigned int keys, size_t token_stride) {
    const unsigned int copies = KEYS * (WIDTH / 4u);
    for (unsigned int copy = threadIdx.x; copy < copies; copy += ATTENTION_FLASH_THREADS) {
        const unsigned int row = copy / (WIDTH / 4u);
        const unsigned int channel = (copy % (WIDTH / 4u)) * 4u;
        float * destination = tile + row * STRIDE + channel;
        if (first + row < keys) {
            // A view can begin at any float. Only aligned sources admit a 16-byte copy.
            const float * source = cache + (size_t) (first + row) * token_stride + channel;
            if ((reinterpret_cast<size_t>(source) & 15u) == 0) {
                __pipeline_memcpy_async(destination, source, 16);
            } else {
                *reinterpret_cast<float4 *>(destination) = load_f32x4_any(source);
            }
        } else {
            *reinterpret_cast<float4 *>(destination) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// A routed attention (ROUTED, tensor.RoutedAttention) is this kernel reading only the key tiles its query block routes,
// with one more term a pooled key block after them. route holds a head's ROUTED_ATTENTION_PARTS rows of WIDTH floats a
// key block, the block's mean key less the mean of those means, its summed values and its mean query, then the mean of
// the means and the means' variance (routed_attention_blocks_f32, routed_attention_center_f32). A block scores every
// key block by its own mean query into shared memory, minus infinity where its rows read the block's keys, and the
// rest's terms sum once for all its rows. A row's exact scores keep the mean key in them, so the pooled terms take the
// row's score of that mean instead: the two differ by a constant of the row, which its softmax does not see.
#define ROUTED_ATTENTION_BLOCK 64u
#define ROUTED_ATTENTION_PARTS 3u
// The reference adds 1e-6 to the squared spread of scores it holds in bits; this holds them in nats, 1e-6 / log2(e)^2.
#define ROUTED_ATTENTION_FLOOR 4.804530139182014e-7f

// routed_attention_pool decides which key blocks query_block's rows read and sums the rest's one term, over a block of
// ATTENTION_FLASH_THREADS threads: routed gets a float a key block in shared memory, minus infinity where the rows read
// the block's keys and the centroid's score of its mean key where they do not; pooled_maximum is the largest of those
// scores, pooled_sum their probabilities relative to it, each counting its block's rows, and values the thread's
// channels of the blocks' summed values by those probabilities. Scores are in nats.
template <unsigned int WIDTH>
__device__ __forceinline__ void routed_attention_pool(
        const float * head_route, unsigned int key_blocks, unsigned int key_value_tokens, unsigned int query_block, float scale,
        float tau, unsigned int sink_keys, unsigned int sink_query_first, unsigned int sink_query_end, float * routed,
        float & pooled_maximum, float & pooled_sum, float (&values)[WIDTH / ATTENTION_FLASH_THREADS + 1u]) {
    const float * means = head_route;
    const float * sums = means + (size_t) key_blocks * WIDTH;
    const float * centroid = sums + (size_t) key_blocks * WIDTH + (size_t) query_block * WIDTH;
    const float * spread = head_route + ((size_t) ROUTED_ATTENTION_PARTS * key_blocks + 1u) * WIDTH;
    float variance = 0.0f;
    for (unsigned int channel = 0; channel < WIDTH; ++channel) {
        variance += centroid[channel] * centroid[channel] * spread[channel];
    }
    const float threshold = tau * sqrtf(variance * scale * scale + ROUTED_ATTENTION_FLOOR);
    const bool reads_all = query_block >= sink_query_first && query_block < sink_query_end;
    for (unsigned int key_block = threadIdx.x; key_block < key_blocks; key_block += ATTENTION_FLASH_THREADS) {
        const float * mean = means + (size_t) key_block * WIDTH;
        float score = 0.0f;
        for (unsigned int channel = 0; channel < WIDTH; ++channel) {
            score += centroid[channel] * mean[channel];
        }
        score *= scale;
        const bool exact = reads_all || score > threshold || key_block < sink_keys ||
            (key_block + 1u >= query_block && key_block <= query_block + 1u);
        routed[key_block] = exact ? -INFINITY : score;
    }
    __syncthreads();
    pooled_maximum = -INFINITY;
    pooled_sum = 0.0f;
    for (unsigned int key_block = 0; key_block < key_blocks; ++key_block) {
        pooled_maximum = fmaxf(pooled_maximum, routed[key_block]);
    }
#pragma unroll
    for (unsigned int index = 0; index < WIDTH / ATTENTION_FLASH_THREADS + 1u; ++index) {
        values[index] = 0.0f;
    }
    for (unsigned int key_block = 0; key_block < key_blocks; ++key_block) {
        const float score = routed[key_block];
        if (score == -INFINITY) {
            continue;
        }
        const float probability = expf(score - pooled_maximum);
        // A pooled block counts its rows in the sum, its values being their sum.
        pooled_sum += probability * (float) (min(key_value_tokens, (key_block + 1u) * ROUTED_ATTENTION_BLOCK) - key_block * ROUTED_ATTENTION_BLOCK);
#pragma unroll
        for (unsigned int index = 0; index < WIDTH / ATTENTION_FLASH_THREADS + 1u; ++index) {
            const unsigned int channel = threadIdx.x + index * ATTENTION_FLASH_THREADS;
            if (channel < WIDTH) {
                values[index] += probability * sums[(size_t) key_block * WIDTH + channel];
            }
        }
    }
}

template <unsigned int WIDTH, unsigned int KEYS, bool MMQ = false, bool ROUTED = false, typename KV>
__device__ __forceinline__ void attention_flash(
        const float * query,
        const KV * key,
        const KV * value,
        const float * key_bias,
        float * output,
        unsigned int query_heads,
        unsigned int key_value_heads,
        unsigned int query_tokens,
        unsigned int key_value_tokens,
        unsigned int key_capacity_tokens,
        float scale,
        unsigned int query_start,
        unsigned int causal,
        unsigned int window,
        float softcap,
        unsigned int workers = 1u,
        const float * route = nullptr,
        float tau = 0.0f,
        unsigned int sink_keys = 0u,
        unsigned int sink_query_first = 0u,
        unsigned int sink_query_end = 0u,
        const float * block_ids = nullptr) {
    constexpr bool vision = MMQ && WIDTH == 96u;
    constexpr unsigned int KEY_STRIDE = WIDTH + ATTENTION_FLASH_KEY_PAD;
    constexpr unsigned int VALUE_STRIDE = WIDTH + ATTENTION_FLASH_VALUE_PAD;
    extern __shared__ float attention_flash_shared[];
    float * key_tile = attention_flash_shared;
    float * value_tile = MMQ ? key_tile : key_tile + KEYS * KEY_STRIDE;
    // A routed block's key block scores, then its pooled terms' summed values.
    float * routed = value_tile + KEYS * VALUE_STRIDE;
    const unsigned int key_blocks = (key_value_tokens + ROUTED_ATTENTION_BLOCK - 1u) / ROUTED_ATTENTION_BLOCK;
    float * pooled_values = routed + key_blocks;
    const unsigned int key_value_head = blockIdx.y;
    const unsigned int sequence = blockIdx.z;
    const unsigned int group = query_heads / key_value_heads;
    const unsigned int rows = query_tokens * group;
    const unsigned int block_row = blockIdx.x * ATTENTION_FLASH_ROWS;
    if (block_row >= rows) {
        return;
    }
    const unsigned int warp = threadIdx.x / CUDA_WARP_WIDTH;
    const unsigned int lane = threadIdx.x % CUDA_WARP_WIDTH;
    const unsigned int g = lane / 4u;
    const unsigned int t = lane % 4u;

    // A lane's two rows: g and g + 8 of its warp's 16.
    unsigned int row_token[2];
    unsigned int row_head[2];
    bool row_valid[2];
    unsigned int row_limit[2];
    unsigned int row_first[2];
    for (unsigned int half = 0; half < 2u; ++half) {
        const unsigned int row = block_row + warp * 16u + g + 8u * half;
        row_valid[half] = row < rows;
        row_token[half] = row_valid[half] ? row / group : 0u;
        row_head[half] = key_value_head * group + (row_valid[half] ? row % group : 0u);
        // A causal row reads keys below its position plus one, and a window keeps the last window of those.
        const unsigned int limit = causal ? query_start + row_token[half] + 1u : key_value_tokens;
        row_limit[half] = row_valid[half] ? min(limit, key_value_tokens) : 0u;
        row_first[half] = causal && window > 0u && limit > window ? limit - window : 0u;
    }

    // Queries as m16n8k16 A fragments, one per 16 channels.
    unsigned int queries[WIDTH / 16u][4];
    unsigned int queries_lo[WIDTH / 16u][4];
    const float * query_row[2];
    for (unsigned int half = 0; half < 2u; ++half) {
        query_row[half] = query + (((size_t) sequence * query_tokens + row_token[half]) * query_heads + row_head[half]) * WIDTH;
    }
    // A routed row's score of the mean key, summed over its quad below.
    const float * head_route = route + (size_t) key_value_head * (ROUTED_ATTENTION_PARTS * key_blocks + 2u) * WIDTH;
    const float * center = head_route + (size_t) ROUTED_ATTENTION_PARTS * key_blocks * WIDTH;
    float mean_score[2] = {0.0f, 0.0f};
#pragma unroll
    for (unsigned int step = 0; step < WIDTH / 16u; ++step) {
        const unsigned int channel = step * 16u + 2u * t;
        float2 low = make_float2(0.0f, 0.0f), high = low, low_far = low, high_far = low;
        if (row_valid[0]) {
            low = make_float2((query_row[0] + channel)[0], (query_row[0] + channel)[1]);
            low_far = make_float2((query_row[0] + channel + 8u)[0], (query_row[0] + channel + 8u)[1]);
        }
        if (row_valid[1]) {
            high = make_float2((query_row[1] + channel)[0], (query_row[1] + channel)[1]);
            high_far = make_float2((query_row[1] + channel + 8u)[0], (query_row[1] + channel + 8u)[1]);
        }
        queries[step][0] = half2_pack(low.x, low.y);
        queries[step][1] = half2_pack(high.x, high.y);
        queries[step][2] = half2_pack(low_far.x, low_far.y);
        queries[step][3] = half2_pack(high_far.x, high_far.y);
        queries_lo[step][0] = half2_remainder(low.x, low.y, queries[step][0]);
        queries_lo[step][1] = half2_remainder(high.x, high.y, queries[step][1]);
        queries_lo[step][2] = half2_remainder(low_far.x, low_far.y, queries[step][2]);
        queries_lo[step][3] = half2_remainder(high_far.x, high_far.y, queries[step][3]);
        if (ROUTED) {
            const float * mean = center + channel;
            mean_score[0] += low.x * mean[0] + low.y * mean[1] + low_far.x * mean[8] + low_far.y * mean[9];
            mean_score[1] += high.x * mean[0] + high.y * mean[1] + high_far.x * mean[8] + high_far.y * mean[9];
        }
        if (MMQ) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 * pair = reinterpret_cast<__half2 *>(&queries[step][i]);
                *pair = __hmul2(*pair, __float2half2_rn(scale));
            }
        }
    }

    // The keys any row of the block reads.
    const unsigned int last_row = min(rows, block_row + ATTENTION_FLASH_ROWS) - 1u;
    const unsigned int first_limit = causal ? query_start + block_row / group + 1u : key_value_tokens;
    const unsigned int key_end = causal ? min(key_value_tokens, query_start + last_row / group + 1u) : key_value_tokens;
    const unsigned int key_begin = causal && window > 0u && first_limit > window ? first_limit - window : 0u;

    const size_t token_stride = (size_t) key_value_heads * WIDTH;
    const KV * key_cache = key + (size_t) sequence * key_capacity_tokens * token_stride + key_value_head * WIDTH;
    const KV * value_cache = value + (size_t) sequence * key_capacity_tokens * token_stride + key_value_head * WIDTH;

    float weighted[WIDTH / 8u][4];
#pragma unroll
    for (unsigned int tile = 0; tile < WIDTH / 8u; ++tile) {
        weighted[tile][0] = weighted[tile][1] = weighted[tile][2] = weighted[tile][3] = 0.0f;
    }
    float maximum[2] = {-INFINITY, -INFINITY};
    float sum[2] = {0.0f, 0.0f};

    float pooled_maximum = -INFINITY;
    float pooled_sum = 0.0f;
    if (ROUTED) {
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            mean_score[half] += __shfl_xor_sync(0xffffffffu, mean_score[half], 1);
            mean_score[half] += __shfl_xor_sync(0xffffffffu, mean_score[half], 2);
            mean_score[half] *= scale;
        }
        float values[WIDTH / ATTENTION_FLASH_THREADS + 1u];
        routed_attention_pool<WIDTH>(head_route, key_blocks, key_value_tokens, blockIdx.x, scale, tau, sink_keys, sink_query_first,
            sink_query_end, routed, pooled_maximum, pooled_sum, values);
#pragma unroll
        for (unsigned int index = 0; index < WIDTH / ATTENTION_FLASH_THREADS + 1u; ++index) {
            const unsigned int channel = threadIdx.x + index * ATTENTION_FLASH_THREADS;
            if (channel < WIDTH) {
                pooled_values[channel] = values[index];
            }
        }
    }
    // The next tile at or after base that the block reads: every tile, or a routed block's exact ones.
    const auto reads_from = [&](unsigned int base) {
        while (ROUTED && base < key_end && routed[base / ROUTED_ATTENTION_BLOCK] != -INFINITY) {
            base += KEYS;
        }
        return base;
    };

    // b13584 splits the padded KV walk of each 8-token by 8-head group
    // across resident blocks. Preserve those FP16 accumulation boundaries
    // locally and combine the partial softmax results in FP32.
    // The 96-wide non-causal variant has one head and 64 queries per
    // tile. Its last KV panel ends at the image boundary without padding.
    const size_t groups = vision ? gridDim.x : ((size_t) query_tokens + 7u) / 8u;
    const size_t tiles = groups * (vision ? query_heads : ((size_t) query_heads + 7u) / 8u);
    const size_t depth = vision ? ((size_t) key_value_tokens + KEYS - 1u) / KEYS :
        (((size_t) key_value_tokens + 255u) / 256u) * (256u / KEYS);
    const size_t work = tiles * depth;
    if (MMQ) {
        workers = work < workers ? (unsigned int) work : workers;
        const unsigned int remainder = workers % tiles;
        if (100u * remainder / workers <= 5u) {
            workers -= remainder;
        }
    }
    float combined[WIDTH / 8u][4] = {};
    float combined_sum[2] = {};
    float combined_max[2] = {-INFINITY, -INFINITY};
    // b13584 fattn-common.cuh combines partials from the last worker
    // backwards. Visit its panels forwards inside each worker, so the
    // half products round in order without storing a second output.
    const size_t first = (key_value_head * groups + blockIdx.x) * depth;
    size_t stop = first + depth;
    const auto previous = [&](size_t end) {
        if (end <= first) return key_end;
        const size_t worker = (end * workers - 1) / work;
        return (unsigned int) ((max(first, worker * work / workers) - first) * KEYS);
    };
    unsigned int start = vision ? previous(stop) : 0u;
    unsigned int base = vision ? start : reads_from(MMQ ? key_begin / KEYS * KEYS : key_begin);
    if (base < key_end) {
        attention_flash_stage<WIDTH, KEYS, KEY_STRIDE>(key_cache, key_tile, base, key_end, token_stride);
        __pipeline_commit();
    }
    while (base < key_end) {
        const bool boundary = vision && first + base / KEYS + 1u >= stop;
        if (boundary) {
            stop = first + start / KEYS;
            start = previous(stop);
        }
        const unsigned int following = boundary ? start : reads_from(base + KEYS);
        // The key tile is in, and every warp finished the last value product, so the value tile is free.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (!MMQ) {
            attention_flash_stage<WIDTH, KEYS, VALUE_STRIDE>(value_cache, value_tile, base, key_end, token_stride);
            __pipeline_commit();
        }

        float scores[KEYS / 8u][4];
#pragma unroll
        for (unsigned int column = 0; column < KEYS / 8u; ++column) {
            scores[column][0] = scores[column][1] = scores[column][2] = scores[column][3] = 0.0f;
            const float * key_row = key_tile + (column * 8u + g) * KEY_STRIDE + 2u * t;
#pragma unroll
            for (unsigned int step = 0; step < WIDTH / 16u; ++step) {
                const float2 near = *reinterpret_cast<const float2 *>(key_row + step * 16u);
                const float2 far = *reinterpret_cast<const float2 *>(key_row + step * 16u + 8u);
                const unsigned int k0 = half2_pack(near.x, near.y), k1 = half2_pack(far.x, far.y);
                mma_f16_16x8x16(scores[column], queries[step], k0, k1);
                if (!MMQ) {
                    mma_f16_16x8x16(scores[column], queries_lo[step], k0, k1);
                    mma_f16_16x8x16(scores[column], queries[step],
                        half2_remainder(near.x, near.y, k0), half2_remainder(far.x, far.y, k1));
                }
            }
        }

        if (MMQ) {
            __syncthreads();
            attention_flash_stage<WIDTH, KEYS, VALUE_STRIDE>(value_cache, value_tile, base, key_end, token_stride);
            __pipeline_commit();
        }
        // Scale, cap, bias and mask the scores, then the running maximum of each of the lane's rows over its quad.
        float tile_maximum[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (unsigned int column = 0; column < KEYS / 8u; ++column) {
#pragma unroll
            for (unsigned int element = 0; element < 4u; ++element) {
                const unsigned int half = element / 2u;
                const unsigned int key_token = base + column * 8u + 2u * t + element % 2u;
                float score = MMQ ? scores[column][element] : scores[column][element] * scale;
                if (softcap > 0.0f) {
                    score = softcap * tanhf(score / softcap);
                }
                if (key_bias != nullptr && key_token < key_value_tokens) {
                    score += key_bias[key_token];
                }
                const bool attended = key_token < row_limit[half] && key_token >= row_first[half] &&
                    (!vision || !block_ids || block_ids[key_token] == block_ids[row_token[half]]);
                scores[column][element] = attended ? score : -INFINITY;
                tile_maximum[half] = fmaxf(tile_maximum[half], scores[column][element]);
            }
        }
        float rescale[2], previous_sum[2];
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            tile_maximum[half] = fmaxf(tile_maximum[half], __shfl_xor_sync(0xffffffffu, tile_maximum[half], 1));
            tile_maximum[half] = fmaxf(tile_maximum[half], __shfl_xor_sync(0xffffffffu, tile_maximum[half], 2));
            // The reference reserves three bits of headroom for the half value product.
            const float next = fmaxf(maximum[half], tile_maximum[half] + (MMQ ? 3.0f * 0.6931f : 0.0f));
            rescale[half] = maximum[half] == -INFINITY ? 0.0f : expf(maximum[half] - next);
            maximum[half] = next;
            if (vision) {
                if (rescale[half] < expf(-20.0f)) rescale[half] = 0.0f;
                previous_sum[half] = sum[half];
                sum[half] = 0.0f;
            } else {
                sum[half] *= rescale[half];
            }
        }
#pragma unroll
        for (unsigned int column = 0; column < KEYS / 8u; ++column) {
#pragma unroll
            for (unsigned int element = 0; element < 4u; ++element) {
                const unsigned int half = element / 2u;
                const float score = scores[column][element];
                const float probability = score == -INFINITY ? 0.0f : expf(score - maximum[half]);
                scores[column][element] = probability;
                sum[half] += probability;
            }
        }
#pragma unroll
        for (unsigned int h = 0; h < 2u; ++h) {
            if (vision) {
                sum[h] += previous_sum[h] * rescale[h];
                rescale[h] = __half2float(__float2half_rn(rescale[h]));
            }
        }
#pragma unroll
        for (unsigned int tile = 0; tile < WIDTH / 8u; ++tile) {
            weighted[tile][0] *= rescale[0];
            weighted[tile][1] *= rescale[0];
            weighted[tile][2] *= rescale[1];
            weighted[tile][3] *= rescale[1];
        }

        // The value tile is in, and every warp finished its scores, so the next key tile may load during the product.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (!MMQ && following < key_end) {
            attention_flash_stage<WIDTH, KEYS, KEY_STRIDE>(key_cache, key_tile, following, key_end, token_stride);
            __pipeline_commit();
        }
#pragma unroll
        for (unsigned int step = 0; step < KEYS / 16u; ++step) {
            // Two score tiles' accumulators are the A fragment of 16 keys.
            const unsigned int probabilities[4] = {
                half2_pack(scores[2u * step][0], scores[2u * step][1]),
                half2_pack(scores[2u * step][2], scores[2u * step][3]),
                half2_pack(scores[2u * step + 1u][0], scores[2u * step + 1u][1]),
                half2_pack(scores[2u * step + 1u][2], scores[2u * step + 1u][3])};
            const float * value_rows = value_tile + (step * 16u + 2u * t) * VALUE_STRIDE + g;
            const unsigned int probabilities_lo[4] = {
                half2_remainder(scores[2u * step][0], scores[2u * step][1], probabilities[0]),
                half2_remainder(scores[2u * step][2], scores[2u * step][3], probabilities[1]),
                half2_remainder(scores[2u * step + 1u][0], scores[2u * step + 1u][1], probabilities[2]),
                half2_remainder(scores[2u * step + 1u][2], scores[2u * step + 1u][3], probabilities[3])};
#pragma unroll
            for (unsigned int tile = 0; tile < WIDTH / 8u; ++tile) {
                const float * column = value_rows + tile * 8u;
                const unsigned int v0 = half2_pack(column[0], column[VALUE_STRIDE]);
                const unsigned int v1 = half2_pack(column[8u * VALUE_STRIDE], column[9u * VALUE_STRIDE]);
                if (MMQ) {
                    unsigned c0 = half2_pack(weighted[tile][0], weighted[tile][1]);
                    unsigned c1 = half2_pack(weighted[tile][2], weighted[tile][3]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                        : "+r"(c0), "+r"(c1)
                        : "r"(probabilities[0]), "r"(probabilities[1]), "r"(probabilities[2]), "r"(probabilities[3]), "r"(v0), "r"(v1));
                    float2 x = __half22float2(*reinterpret_cast<__half2 *>(&c0));
                    float2 y = __half22float2(*reinterpret_cast<__half2 *>(&c1));
                    weighted[tile][0] = x.x; weighted[tile][1] = x.y;
                    weighted[tile][2] = y.x; weighted[tile][3] = y.y;
                } else {
                    mma_f16_16x8x16(weighted[tile], probabilities, v0, v1);
                    mma_f16_16x8x16(weighted[tile], probabilities_lo, v0, v1);
                    mma_f16_16x8x16(weighted[tile], probabilities,
                        half2_remainder(column[0], column[VALUE_STRIDE], v0),
                        half2_remainder(column[8u * VALUE_STRIDE], column[9u * VALUE_STRIDE], v1));
                }
            }
        }
        if (MMQ) {
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const size_t tile = (row_head[h] / 8u) * groups + row_token[h] / 8u;
                const size_t index = tile * depth + base / KEYS;
                // Worker w starts at floor(w * work / workers).
                if (vision ? !boundary : following < key_end &&
                    ((index + 1u) * workers - 1u) / work == ((index + 2u) * workers - 1u) / work) {
                    continue;
                }
                const float top = fmaxf(combined_max[h], maximum[h]);
                const float kept = combined_max[h] == -INFINITY || (vision && combined_max[h] - top < -20.0f)
                    ? 0.0f : expf(combined_max[h] - top);
                const float added = maximum[h] == -INFINITY || (vision && maximum[h] - top < -20.0f)
                    ? 0.0f : expf(maximum[h] - top);
                if (vision) {
                    sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 2);
                    sum[h] += __shfl_xor_sync(0xffffffffu, sum[h], 1);
                }
                combined_sum[h] = kept * combined_sum[h] + added * sum[h];
                combined_max[h] = top;
                sum[h] = 0.0f;
                maximum[h] = -INFINITY;
#pragma unroll
                for (unsigned int column = 0; column < WIDTH / 8u; ++column) {
#pragma unroll
                    for (unsigned int j = 2u * h; j < 2u * h + 2u; ++j) {
                        combined[column][j] = kept * combined[column][j] + added * weighted[column][j];
                        weighted[column][j] = 0.0f;
                    }
                }
            }
            if (following < key_end) {
                __syncthreads();
                attention_flash_stage<WIDTH, KEYS, KEY_STRIDE>(key_cache, key_tile, following, key_end, token_stride);
                __pipeline_commit();
            }
        }
        base = following;
    }

#pragma unroll
    for (unsigned int half = 0; half < 2u; ++half) {
        if (MMQ) {
            sum[half] = combined_sum[half];
            if (vision) continue;
        }
        sum[half] += __shfl_xor_sync(0xffffffffu, sum[half], MMQ ? 2 : 1);
        sum[half] += __shfl_xor_sync(0xffffffffu, sum[half], MMQ ? 1 : 2);
    }
    if (ROUTED && pooled_maximum != -INFINITY) {
        // The pooled terms, the row's last tile: their scores are of keys less the mean key, the row's exact ones not.
        __syncthreads();
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            const float level = pooled_maximum + mean_score[half];
            const float next = fmaxf(maximum[half], level);
            const float kept = maximum[half] == -INFINITY ? 0.0f : expf(maximum[half] - next);
            const float pooled = expf(level - next);
            sum[half] = sum[half] * kept + pooled * pooled_sum;
#pragma unroll
            for (unsigned int tile = 0; tile < WIDTH / 8u; ++tile) {
                const float * tail = pooled_values + tile * 8u + 2u * t;
                weighted[tile][2u * half] = weighted[tile][2u * half] * kept + pooled * tail[0];
                weighted[tile][2u * half + 1u] = weighted[tile][2u * half + 1u] * kept + pooled * tail[1];
            }
        }
    }
#pragma unroll
    for (unsigned int half = 0; half < 2u; ++half) {
        if (!row_valid[half]) {
            continue;
        }
        const float inverse = attention_row_inverse(sum[half]);
        float * out = output + (((size_t) sequence * query_tokens + row_token[half]) * query_heads + row_head[half]) * WIDTH + 2u * t;
#pragma unroll
        for (unsigned int tile = 0; tile < WIDTH / 8u; ++tile) {
            const auto & result = MMQ ? combined[tile] : weighted[tile];
            *reinterpret_cast<float2 *>(out + tile * 8u) =
                make_float2(result[2u * half] * inverse, result[2u * half + 1u] * inverse);
        }
    }
}

// attention_flash_64_f32, attention_flash_128_f32 and attention_flash_256_f32 take heads of 64, 128 and 256
// channels; the key tiles narrow as the heads widen, so a block's accumulators and tiles fit two blocks a
// multiprocessor.
// attention_flash_<width>_bf16_cache_f32 read a BF16 cache.
#define ATTENTION_FLASH_ARGUMENTS(KV) \
        const float * query, const KV * key, const KV * value, const float * key_bias, float * output, \
        unsigned int query_heads, unsigned int key_value_heads, unsigned int query_tokens, \
        unsigned int key_value_tokens, unsigned int key_capacity_tokens, float scale, unsigned int query_start, \
        unsigned int causal, unsigned int window, float softcap
#define ATTENTION_FLASH_FORWARD \
        query, key, value, key_bias, output, query_heads, key_value_heads, query_tokens, key_value_tokens, \
        key_capacity_tokens, scale, query_start, causal, window, softcap

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_64_f32(ATTENTION_FLASH_ARGUMENTS(float)) {
    attention_flash<64u, 64u>(ATTENTION_FLASH_FORWARD);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_128_f32(ATTENTION_FLASH_ARGUMENTS(float)) {
    attention_flash<128u, 32u>(ATTENTION_FLASH_FORWARD);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) mmq_attention_96_f32(
        const float * query, const float * key, const float * value, const float * block_ids, float * output,
        unsigned int heads, unsigned int tokens, float scale, unsigned int workers) {
    attention_flash<96u, 64u, true>(query, key, value, nullptr, output, heads, heads, tokens, tokens, tokens, scale,
        0u, 0u, 0u, 0.0f, workers, nullptr, 0.0f, 0u, 0u, 0u, block_ids);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) mmq_attention_f32(
        ATTENTION_FLASH_ARGUMENTS(float), unsigned int workers) {
    attention_flash<128u, 64u, true>(ATTENTION_FLASH_FORWARD, workers);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_256_f32(ATTENTION_FLASH_ARGUMENTS(float)) {
    attention_flash<256u, 16u>(ATTENTION_FLASH_FORWARD);
}

// routed_attention_f32 is a routed attention (tensor.RoutedAttention) over heads of 128 channels, a block a query block
// of one head: the grid is the query blocks by the heads, and shared memory holds the tiles, a float a key block and a
// float a channel.
extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) routed_attention_f32(
        const float * query, const float * key, const float * value, const float * route, float * output,
        unsigned int heads, unsigned int tokens, float scale, float tau,
        unsigned int sink_keys, unsigned int sink_query_first, unsigned int sink_query_end) {
    attention_flash<128u, 32u, false, true>(query, key, value, nullptr, output, heads, heads, tokens, tokens, tokens, scale,
        0u, 0u, 0u, 0.0f, 1u, route, tau, sink_keys, sink_query_first, sink_query_end);
}

// routed_attention_blocks_f32 writes a head's key blocks into route for routed_attention_f32, a block a key block of
// one head and a thread a channel: the block's mean key, its summed values and its mean query.
extern "C" __global__ void __launch_bounds__(128) routed_attention_blocks_f32(
        const float * query, const float * key, const float * value, float * route, unsigned int heads, unsigned int tokens) {
    constexpr unsigned int WIDTH = 128u;
    const unsigned int blocks = (tokens + ROUTED_ATTENTION_BLOCK - 1u) / ROUTED_ATTENTION_BLOCK;
    const unsigned int block = blockIdx.x, head = blockIdx.y, channel = threadIdx.x;
    const unsigned int first = block * ROUTED_ATTENTION_BLOCK, end = min(tokens, first + ROUTED_ATTENTION_BLOCK);
    float mean_query = 0.0f, mean_key = 0.0f, values = 0.0f;
    for (unsigned int token = first; token < end; ++token) {
        const size_t at = ((size_t) token * heads + head) * WIDTH + channel;
        mean_query += query[at];
        mean_key += key[at];
        values += value[at];
    }
    const float rows = (float) (end - first);
    float * head_route = route + (size_t) head * (ROUTED_ATTENTION_PARTS * blocks + 2u) * WIDTH;
    head_route[(size_t) block * WIDTH + channel] = mean_key / rows;
    head_route[((size_t) blocks + block) * WIDTH + channel] = values;
    head_route[((size_t) 2u * blocks + block) * WIDTH + channel] = mean_query / rows;
}

// routed_attention_center_f32 takes the mean of a head's mean keys out of them, and writes that mean and the variance
// the means are left with after the head's blocks: a block a head, a thread a channel.
extern "C" __global__ void __launch_bounds__(128) routed_attention_center_f32(float * route, unsigned int tokens) {
    constexpr unsigned int WIDTH = 128u;
    const unsigned int blocks = (tokens + ROUTED_ATTENTION_BLOCK - 1u) / ROUTED_ATTENTION_BLOCK;
    const unsigned int channel = threadIdx.x;
    float * means = route + (size_t) blockIdx.x * (ROUTED_ATTENTION_PARTS * blocks + 2u) * WIDTH;
    float center = 0.0f;
    for (unsigned int block = 0; block < blocks; ++block) {
        center += means[(size_t) block * WIDTH + channel];
    }
    center /= (float) blocks;
    float variance = 0.0f;
    for (unsigned int block = 0; block < blocks; ++block) {
        const float centred = means[(size_t) block * WIDTH + channel] - center;
        means[(size_t) block * WIDTH + channel] = centred;
        variance += centred * centred;
    }
    means[(size_t) ROUTED_ATTENTION_PARTS * blocks * WIDTH + channel] = center;
    means[((size_t) ROUTED_ATTENTION_PARTS * blocks + 1u) * WIDTH + channel] = variance / (float) blocks;
}

// routed_attention_plan_f32 plans a routed attention for the int8 kernel (int8_attention_routed_bf16_f32), whose query
// and key tiles each hold two blocks: a block a query tile of one head, a thread a channel, and shared memory a float a
// key block for each of the tile's two query blocks. For each query block it writes into pool the pooled term, its
// score's maximum, its sum and its WIDTH summed values (routed_attention_pool); for the tile, into tiles, the count of
// key tiles its rows read, then each of them in ascending order, its index in the low 28 bits and above them four bits
// a query block and a key block of the tile: whether the first query block reads the first key block, the second key
// block, then the same for the second query block.
extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) routed_attention_plan_f32(
        const float * route, float * pool, unsigned int * tiles, unsigned int tokens, float scale, float tau,
        unsigned int sink_keys, unsigned int sink_query_first, unsigned int sink_query_end) {
    constexpr unsigned int WIDTH = 128u;
    extern __shared__ float routed_attention_plan_shared[];
    const unsigned int blocks = (tokens + ROUTED_ATTENTION_BLOCK - 1u) / ROUTED_ATTENTION_BLOCK;
    const unsigned int key_tiles = (blocks + 1u) / 2u;
    const unsigned int tile = blockIdx.x, head = blockIdx.y;
    const float * head_route = route + (size_t) head * (ROUTED_ATTENTION_PARTS * blocks + 2u) * WIDTH;
    for (unsigned int half = 0; half < 2u && 2u * tile + half < blocks; ++half) {
        const unsigned int query_block = 2u * tile + half;
        float pooled_maximum, pooled_sum, values[WIDTH / ATTENTION_FLASH_THREADS + 1u];
        routed_attention_pool<WIDTH>(head_route, blocks, tokens, query_block, scale, tau, sink_keys, sink_query_first, sink_query_end,
            routed_attention_plan_shared + half * blocks, pooled_maximum, pooled_sum, values);
        float * term = pool + ((size_t) head * blocks + query_block) * (WIDTH + 2u);
        if (threadIdx.x == 0) {
            term[0] = pooled_maximum;
            term[1] = pooled_sum;
        }
        term[2u + threadIdx.x] = values[0];
    }
    // routed_attention_pool's barrier follows its scores, so the first warp reads both query blocks' decisions.
    if (threadIdx.x >= CUDA_WARP_WIDTH) {
        return;
    }
    const auto exact = [&](unsigned int half, unsigned int key_block) {
        return 2u * tile + half < blocks && key_block < blocks && routed_attention_plan_shared[half * blocks + key_block] == -INFINITY;
    };
    unsigned int * list = tiles + ((size_t) head * gridDim.x + tile) * (1u + key_tiles);
    unsigned int count = 0;
    for (unsigned int first = 0; first < key_tiles; first += CUDA_WARP_WIDTH) {
        const unsigned int key_tile = first + threadIdx.x;
        unsigned int reads = 0;
        if (key_tile < key_tiles) {
            reads = exact(0u, 2u * key_tile) | exact(0u, 2u * key_tile + 1u) << 1 | exact(1u, 2u * key_tile) << 2 |
                exact(1u, 2u * key_tile + 1u) << 3;
        }
        const unsigned int ballot = __ballot_sync(0xffffffffu, reads != 0u);
        if (reads != 0u) {
            list[1u + count + __popc(ballot & ((1u << threadIdx.x) - 1u))] = key_tile | reads << 28;
        }
        count += __popc(ballot);
    }
    if (threadIdx.x == 0) {
        list[0] = count;
    }
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_64_bf16_cache_f32(
        ATTENTION_FLASH_ARGUMENTS(__nv_bfloat16)) {
    attention_flash<64u, 64u>(ATTENTION_FLASH_FORWARD);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_128_bf16_cache_f32(
        ATTENTION_FLASH_ARGUMENTS(__nv_bfloat16)) {
    attention_flash<128u, 32u>(ATTENTION_FLASH_FORWARD);
}

extern "C" __global__ void __launch_bounds__(ATTENTION_FLASH_THREADS) attention_flash_256_bf16_cache_f32(
        ATTENTION_FLASH_ARGUMENTS(__nv_bfloat16)) {
    attention_flash<256u, 16u>(ATTENTION_FLASH_FORWARD);
}
extern "C" __global__ void concat_f32(
        const float * left,
        const float * right,
        float * output,
        unsigned int inner,
        unsigned int left_axis,
        unsigned int right_axis,
        unsigned int axis,
        unsigned int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const unsigned int inner_index = index % inner;
        const unsigned int axis_outer = index / inner;
        const unsigned int output_axis = left_axis + right_axis;
        const unsigned int axis_index = axis_outer % output_axis;
        const unsigned int outer_index = axis_outer / output_axis;
        output[index] = axis_index < left_axis
            ? left[(outer_index * left_axis + axis_index) * inner + inner_index]
            : right[(outer_index * right_axis + axis_index - left_axis) * inner + inner_index];
    }
}

// Causal BF16 attention for a prompt or its last cached row. One warp owns
// sixteen queries. In each four-lane group, lane t owns columns 2t and 2t+1
// in both halves of the MMA tile. Keep the running maximum unscaled and the
// mass lane-local until the last tile. Premature rounding changes greedy
// choices even where the top two BF16 logits would otherwise tie.
extern "C" __device__ float __nv_logf(float);
__device__ __forceinline__ unsigned int attention_causal_pair(float a, float b) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned int *>(&pair);
}

template <unsigned int N>
__device__ __forceinline__ void
attention_causal_heads(const float * query, const unsigned short * key, const unsigned short * value, float * output,
                       unsigned int heads, unsigned int kvheads, unsigned int rows, unsigned int keys, float scale) {
    const unsigned lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const unsigned row = blockIdx.x * 64 + (threadIdx.x / 32) * 16;
    if (row >= rows)
        return;
    const unsigned head = blockIdx.y, seq = blockIdx.z;
    const unsigned stride = kvheads * 128;
    const size_t offset = ((size_t)seq * keys * kvheads + head / (heads / kvheads)) * 128;
    key += offset;
    value += offset;
    const unsigned splits = N == 128 ? (keys + 127) / 128 : 1;
    const float logscale = scale * 1.4426950408889634f;
    // At most four independent 128-key partitions. Longer sequences stream
    // in reverse order with constant storage.
    float part[N == 128 ? 4 : 1][16][4], lse[N == 128 ? 4 : 1][2];
    for (unsigned partno = 0; partno < splits; ++partno) {
        float acc[16][4] = {};
        float peak[2] = {-INFINITY, -INFINITY}, mass[2] = {};
        const int low = N == 128 ? partno * 128 : 0;
        const int high = N == 128 ? low : ((min(keys - 1, keys - rows + row + 15)) / N) * N;
        for (int base = high; base >= low; base -= N) {
            float scores[N / 8][4] = {};
#pragma unroll
            for (unsigned d = 0; d < 128; d += 16) {
                unsigned a[4];
#pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    const unsigned r = min(row + g + 8 * (i % 2), rows - 1);
                    const float * p = query + (((size_t)seq * rows + r) * heads + head) * 128 + d + 2 * t + (i / 2) * 8;
                    a[i] = attention_causal_pair(p[0], p[1]);
                }
#pragma unroll
                for (unsigned c = 0; c < N / 8; c++) {
                    const unsigned r = min(base + c * 8 + g, keys - 1);
                    const unsigned short * p = key + (size_t)r * stride + d + 2 * t;
                    attention_mma(scores[c], a, *reinterpret_cast<const unsigned *>(p),
                                  *reinterpret_cast<const unsigned *>(p + 8));
                }
            }
#pragma unroll
            for (unsigned half = 0; half < 2; half++) {
                const unsigned limit = keys - rows + row + g + 8 * half;
                float top = peak[half];
#pragma unroll
                for (unsigned c = 0; c < N / 8; c++) {
#pragma unroll
                    for (unsigned r = 0; r < 2; r++) {
                        float & x = scores[c][2 * half + r];
                        const unsigned index = base + c * 8 + 2 * t + r;
                        if (index > limit || index >= keys)
                            x = -INFINITY;
                        top = fmaxf(top, x);
                    }
                }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
                const float pivot = top == -INFINITY ? 0.f : top;
                const float alpha = __nv_exp2f((peak[half] - pivot) * logscale);
                peak[half] = top;
                mass[half] *= alpha;
#pragma unroll
                for (unsigned c = 0; c < N / 8; c++) {
#pragma unroll
                    for (unsigned r = 0; r < 2; r++) {
                        float & x = scores[c][2 * half + r];
                        x = __nv_exp2f(__fmul_rn(x, logscale) - __fmul_rn(pivot, logscale));
                        mass[half] += x;
                    }
                }
#pragma unroll
                for (unsigned c = 0; c < 16; c++) {
                    acc[c][half * 2] *= alpha;
                    acc[c][half * 2 + 1] *= alpha;
                }
            }
#pragma unroll
            for (unsigned step = 0; step < N / 16; step++) {
                unsigned a[4];
#pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    const float * p = scores[2 * step + i / 2] + 2 * (i % 2);
                    a[i] = attention_causal_pair(p[0], p[1]);
                }
#pragma unroll
                for (unsigned c = 0; c < 16; c++) {
                    unsigned b[2];
#pragma unroll
                    for (unsigned i = 0; i < 2; i++) {
                        const unsigned r = base + 16 * step + 2 * t + 8 * i;
                        unsigned x = r < keys ? value[(size_t)r * stride + 8 * c + g] : 0;
                        unsigned y = r + 1 < keys ? value[(size_t)(r + 1) * stride + 8 * c + g] : 0;
                        b[i] = x | (y << 16);
                    }
                    attention_mma(acc[c], a, b[0], b[1]);
                }
            }
        }
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            float sum = mass[h];
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            lse[partno][h] = peak[h] * scale + __logf(sum);
            float inv = attention_row_frcp(sum);
#pragma unroll
            for (unsigned c = 0; c < 16; c++) {
                part[partno][c][2 * h] = acc[c][2 * h] * inv;
                part[partno][c][2 * h + 1] = acc[c][2 * h + 1] * inv;
            }
        }
    }
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const unsigned r = row + g + 8 * h;
        if (r >= rows)
            continue;
        float * out = output + (((size_t)seq * rows + r) * heads + head) * 128 + 2 * t;
        // Merge normalized partial products in log space. Use the full
        // precision exp and log here, even in the fast-math module.
        float weights[4] = {1, 0, 0, 0};
        if (N == 128) {
            float peak = -INFINITY;
            for (unsigned i = 0; i < splits; i++)
                peak = fmaxf(peak, lse[i][h]);
            float terms[4] = {};
            for (unsigned i = 0; i < splits; i++)
                terms[i] = __nv_expf(lse[i][h] - peak);
            float total = peak + __nv_logf((terms[0] + terms[2]) + (terms[1] + terms[3]));
            for (unsigned i = 0; i < splits; i++)
                weights[i] = __nv_expf(lse[i][h] - total);
        }
#pragma unroll
        for (unsigned c = 0; c < 16; c++) {
#pragma unroll
            for (unsigned j = 0; j < 2; j++) {
                float v = 0;
                for (unsigned i = 0; i < splits; i++)
                    v += weights[i] * part[i][c][2 * h + j];
                out[c * 8 + j] = v;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 1)
    attention_causal_bf16_f32(const float * query, const unsigned short * key, const unsigned short * value,
                              float * output, unsigned int heads, unsigned int kvheads, unsigned int rows,
                              unsigned int keys, float scale) {
    if (keys > 128 && keys <= 512) {
        attention_causal_heads<128>(query, key, value, output, heads, kvheads, rows, keys, scale);
    } else if (rows == 1) {
        attention_causal_heads<32>(query, key, value, output, heads, kvheads, rows, keys, scale);
    } else {
        attention_causal_heads<64>(query, key, value, output, heads, kvheads, rows, keys, scale);
    }
}
