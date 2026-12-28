// ops_f32_norms.cuh: RMS and layer norms with their fused forms, softmaxes and the GQA head reduction, in ops_f32.cu's order. ops_f32.cu
// includes it once; it compiles only there.

extern "C" __global__ void rms_norm_f32(
        const float * input,
        float * output,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = input[offset + column];
        sum_squares = __fmaf_rn(value, value, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        output[offset + column] = __fmul_rn(input[offset + column], inverse);
    }
}

// ggml-cpu accumulates rounded F32 squares in double. Keep the mean,
// square root and reciprocal separately rounded before BF16 projections.
extern "C" __global__ void rms_norm_double_sum_f32(
        const float * input, float * output, unsigned int width, unsigned int rows, float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    double sum = 0.0;
    for (unsigned int i = threadIdx.x; i < width; i += blockDim.x) {
        const float value = input[offset + i];
        sum = __dadd_rn(sum, (double)__fmul_rn(value, value));
    }
    __shared__ double partial[256];
    partial[threadIdx.x] = sum;
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            partial[threadIdx.x] = __dadd_rn(partial[threadIdx.x], partial[threadIdx.x + stride]);
        }
    }
    __syncthreads();
    const float mean = __double2float_rn(__ddiv_rn(partial[0], (double)width));
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, epsilon)));
    for (unsigned int i = threadIdx.x; i < width; i += blockDim.x) {
        output[offset + i] = __fmul_rn(input[offset + i], scale);
    }
}

extern "C" __global__ void weighted_rms_norm_f32(
        const float * input,
        const float * weight,
        float * output,
        unsigned int width,
        unsigned int rows,
        unsigned int weight_rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = input[offset + column];
        sum_squares = __fmaf_rn(value, value, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        output[offset + column] = __fmul_rn(__fmul_rn(input[offset + column], inverse), weight[(row % weight_rows) * width + column]);
    }
}

extern "C" __global__ void weighted_rms_norm_add_f32(
        const float * left,
        const float * right,
        const float * weight,
        float * output,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(left[offset + column], right[offset + column]);
        sum_squares = __fmaf_rn(merged, merged, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(left[offset + column], right[offset + column]);
        output[offset + column] = __fmul_rn(__fmul_rn(merged, inverse), weight[column]);
    }
}

// weighted_rms_norm_bias_f32 folds a per-channel rank-1 bias add directly into
// weighted RMS normalization, reading input once in registers when it fits.
extern "C" __global__ void weighted_rms_norm_bias_f32(
        const float * input,
        const float * bias,
        const float * weight,
        float * output,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = (size_t) row * width;
    __shared__ float partial[256];
    if (width <= NORM_ROW_VALUES * blockDim.x) {
        float values[NORM_ROW_VALUES];
        float sum_squares = 0.0f;
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            const float merged = column < width ? __fadd_rn(input[offset + column], bias[column]) : 0.0f;
            values[index] = merged;
            sum_squares = __fmaf_rn(merged, merged, sum_squares);
        }
        const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            if (column >= width) {
                break;
            }
            output[offset + column] = __fmul_rn(__fmul_rn(values[index], inverse), weight[column]);
        }
        return;
    }
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(input[offset + column], bias[column]);
        sum_squares = __fmaf_rn(merged, merged, sum_squares);
    }
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(input[offset + column], bias[column]);
        output[offset + column] = __fmul_rn(__fmul_rn(merged, inverse), weight[column]);
    }
}

// weighted_rms_norm_bias_rope_3axis_f32 fuses optional rank-1 bias add,
// weighted RMS normalization across all heads of a token, and 3-axis
// partitioned RoPE in one pass, sharing per-token sin/cos tables across heads.
// rope_rotated is a value pair rotated by an angle of sine s and cosine c, each sum fused with x0's product as the
// rotation compiled.
__device__ __forceinline__ float2 rope_rotated(float x0, float x1, float s, float c) {
    return make_float2(__fmaf_rn(x0, c, -__fmul_rn(x1, s)), __fmaf_rn(x0, s, __fmul_rn(x1, c)));
}

extern "C" __global__ void weighted_rms_norm_bias_rope_3axis_f32(
        const float * input,
        const float * bias,
        const float * weight,
        const unsigned int * pos0,
        const unsigned int * pos1,
        const unsigned int * pos2,
        float * output,
        unsigned int c0,
        unsigned int c1,
        unsigned int c2,
        unsigned int heads,
        unsigned int tokens,
        float frequency_base,
        float epsilon) {
    const unsigned int token = blockIdx.x;
    if (token >= tokens) {
        return;
    }
    const unsigned int head_width = c0 + c1 + c2;
    const unsigned int head_pairs = head_width >> 1;
    const unsigned int width = head_width * heads;
    const unsigned int total_pairs = width >> 1;
    const size_t offset = (size_t) token * width;

    __shared__ float partial[256];
    __shared__ float s_sin[128];
    __shared__ float s_cos[128];

    if (threadIdx.x < head_pairs) {
        const unsigned int p0 = c0 >> 1;
        const unsigned int p01 = (c0 + c1) >> 1;
        unsigned int axis_pos;
        unsigned int local_pair;
        unsigned int axis_dim;
        if (threadIdx.x < p0) {
            axis_pos = pos0[token];
            local_pair = threadIdx.x;
            axis_dim = c0;
        } else if (threadIdx.x < p01) {
            axis_pos = pos1[token];
            local_pair = threadIdx.x - p0;
            axis_dim = c1;
        } else {
            axis_pos = pos2[token];
            local_pair = threadIdx.x - p01;
            axis_dim = c2;
        }
        const float theta = __fmul_rn((float) axis_pos, exp2f(__fmul_rn(log2f(frequency_base),
            approximate_quotient(__fmul_rn((float) local_pair, -2.0f), (float) axis_dim))));
        float sine;
        float cosine;
        sincosf(theta, &sine, &cosine);
        s_sin[threadIdx.x] = sine;
        s_cos[threadIdx.x] = cosine;
    }

    const float2 * in2 = reinterpret_cast<const float2 *>(input + offset);
    const float2 * bias2 = bias != nullptr ? reinterpret_cast<const float2 *>(bias) : nullptr;
    const float2 * weight2 = reinterpret_cast<const float2 *>(weight);
    float2 * out2 = reinterpret_cast<float2 *>(output + offset);

    if (total_pairs <= 8u * blockDim.x) {
        float2 vals[8];
        float sum_squares = 0.0f;
#pragma unroll
        for (unsigned int slot = 0; slot < 8u; ++slot) {
            const unsigned int pair = threadIdx.x + slot * blockDim.x;
            if (pair < total_pairs) {
                float2 v = in2[pair];
                if (bias2 != nullptr) {
                    const float2 b = bias2[pair];
                    v.x = __fadd_rn(v.x, b.x);
                    v.y = __fadd_rn(v.y, b.y);
                }
                vals[slot] = v;
                sum_squares = __fadd_rn(sum_squares, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y)));
            }
        }
        const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
#pragma unroll
        for (unsigned int slot = 0; slot < 8u; ++slot) {
            const unsigned int pair = threadIdx.x + slot * blockDim.x;
            if (pair < total_pairs) {
                const float2 w = weight2[pair];
                const float x0 = __fmul_rn(__fmul_rn(vals[slot].x, inverse), w.x);
                const float x1 = __fmul_rn(__fmul_rn(vals[slot].y, inverse), w.y);
                const unsigned int hp = pair % head_pairs;
                const float s = s_sin[hp];
                const float c = s_cos[hp];
                out2[pair] = rope_rotated(x0, x1, s, c);
            }
        }
        return;
    }

    float sum_squares = 0.0f;
    for (unsigned int pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
        float2 v = in2[pair];
        if (bias2 != nullptr) {
            const float2 b = bias2[pair];
            v.x = __fadd_rn(v.x, b.x);
            v.y = __fadd_rn(v.y, b.y);
        }
        sum_squares = __fadd_rn(sum_squares, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y)));
    }
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int pair = threadIdx.x; pair < total_pairs; pair += blockDim.x) {
        float2 v = in2[pair];
        if (bias2 != nullptr) {
            const float2 b = bias2[pair];
            v.x = __fadd_rn(v.x, b.x);
            v.y = __fadd_rn(v.y, b.y);
        }
        const float2 w = weight2[pair];
        const float x0 = __fmul_rn(__fmul_rn(v.x, inverse), w.x);
        const float x1 = __fmul_rn(__fmul_rn(v.y, inverse), w.y);
        const unsigned int hp = pair % head_pairs;
        const float s = s_sin[hp];
        const float c = s_cos[hp];
        out2[pair] = rope_rotated(x0, x1, s, c);
    }
}

extern "C" __global__ void weighted_rms_norm_q8_0_f32(
        const float * input,
        const float * weight,
        float * output,
        unsigned char * quantized,
        unsigned int width,
        unsigned int rows,
        unsigned int weight_rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    const float * row_weight = weight + (row % weight_rows) * width;
    const unsigned int blocks_per_row = width / Q8_0_BLOCK_WIDTH;
    const unsigned int lane = threadIdx.x % CUDA_WARP_WIDTH;
    __shared__ float partial[256];
    // A row of at most NORM_ROW_VALUES values a thread is read once, every load in flight at once, and normalized from
    // the registers; the sum keeps the strided loop's order, so either way gives the same bits.
    if (width <= NORM_ROW_VALUES * blockDim.x) {
        float values[NORM_ROW_VALUES], weights[NORM_ROW_VALUES];
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            values[index] = column < width ? input[offset + column] : 0.0f;
            weights[index] = column < width ? row_weight[column] : 0.0f;
        }
        float sum_squares = 0.0f;
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            sum_squares = __fmaf_rn(values[index], values[index], sum_squares);
        }
        const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            if (column >= width) {
                break;
            }
            const float value = __fmul_rn(__fmul_rn(values[index], inverse), weights[index]);
            output[offset + column] = value;
            store_q8_input_warp(quantized, row * blocks_per_row + column / Q8_0_BLOCK_WIDTH, value, lane);
        }
        return;
    }
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = input[offset + column];
        sum_squares = __fmaf_rn(value, value, sum_squares);
    }
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float value = __fmul_rn(__fmul_rn(input[offset + column], inverse), row_weight[column]);
        output[offset + column] = value;
        store_q8_input_warp(quantized, row * blocks_per_row + column / Q8_0_BLOCK_WIDTH, value, lane);
    }
}

extern "C" __global__ void weighted_rms_norm_add_q8_0_f32(
        const float * left,
        const float * right,
        const float * weight,
        float * output,
        unsigned char * quantized,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(left[offset + column], right[offset + column]);
        sum_squares = __fmaf_rn(merged, merged, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    const unsigned int blocks_per_row = width / Q8_0_BLOCK_WIDTH;
    const unsigned int lane = threadIdx.x % CUDA_WARP_WIDTH;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float merged = __fadd_rn(left[offset + column], right[offset + column]);
        const float normalized = __fmul_rn(__fmul_rn(merged, inverse), weight[column]);
        output[offset + column] = normalized;
        store_q8_input_warp(
            quantized,
            row * blocks_per_row + column / Q8_0_BLOCK_WIDTH,
            normalized,
            lane);
    }
}

extern "C" __global__ void weighted_rms_gate_f32(
        const float * left,
        const float * right,
        const float * gate,
        const float * weight,
        float * output,
        unsigned int activation,
        unsigned int use_add,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float source = __fadd_rn(left[offset + column],
            use_add != 0 ? right[offset + column] : 0.0f);
        sum_squares = __fmaf_rn(source, source, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const unsigned int index = offset + column;
        const float source = __fadd_rn(left[index], use_add != 0 ? right[index] : 0.0f);
        output[index] = __fmul_rn(__fmul_rn(__fmul_rn(source, inverse), weight[column]),
            activated_gate_value(gate[index], activation));
    }
}

extern "C" __global__ void weighted_rms_gate_q8_0_f32(
        const float * left,
        const float * right,
        const float * gate,
        const float * weight,
        float * output,
        unsigned char * quantized,
        unsigned int activation,
        unsigned int use_add,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned int offset = row * width;
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float source = __fadd_rn(left[offset + column],
            use_add != 0 ? right[offset + column] : 0.0f);
        sum_squares = __fmaf_rn(source, source, sum_squares);
    }
    __shared__ float partial[256];
    const float inverse = rms_inverse(block_sum_f32(sum_squares, partial), (float) width, epsilon);
    const unsigned int blocks_per_row = width / Q8_0_BLOCK_WIDTH;
    const unsigned int lane = threadIdx.x % CUDA_WARP_WIDTH;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const unsigned int index = offset + column;
        const float source = __fadd_rn(left[index], use_add != 0 ? right[index] : 0.0f);
        const float value = __fmul_rn(__fmul_rn(__fmul_rn(source, inverse), weight[column]),
            activated_gate_value(gate[index], activation));
        output[index] = value;
        store_q8_input_warp(
            quantized,
            row * blocks_per_row + column / Q8_0_BLOCK_WIDTH,
            value,
            lane);
    }
}

// The layer-norm rows (layer_norm_f32, layer_norm_modulate_f32, layer_norm_modulate_bf16_f32) name the rounding of
// each step. The driver compiles this PTX when it loads it, and it may fuse a product into a following sum or difference
// that names no rounding of its own, choosing by the shape of the code around it: once layer_norm_modulate_f32 held a
// row in registers (835d439d4) it fused the mean, the row's sum times the width's reciprocal, into each centred value,
// so every layer norm of Unlimited-OCR's projector came out an ulp apart from the rows its exact suite was recorded on,
// and its paired reading two tokens short (ocr-determinism). Each step written with its rounding compiles to that step
// alone, whichever way a row is read and whichever driver compiles it (rounding.cuh, kernels/manifest.json
// roundedFunctions).

extern "C" __global__ void layer_norm_f32(
        const float * input,
        float * output,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    float sum = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        sum = __fadd_rn(sum, input[offset + column]);
    }
    __shared__ float partial[256];
    const float reciprocal = approximate_reciprocal((float) width);
    const float mean = __fmul_rn(block_sum_f32(sum, partial), reciprocal);
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float centered = __fsub_rn(input[offset + column], mean);
        sum_squares = __fmaf_rn(centered, centered, sum_squares);
    }
    // The variance and epsilon are added after the variance is rounded, as this kernel was compiled for the exact
    // suites recorded on it; the modulated rows add them in one fused step (layer_norm_modulate_row).
    const float variance = __fmul_rn(block_sum_f32(sum_squares, partial), reciprocal);
    const float inverse = rsqrtf(__fadd_rn(variance, epsilon));
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        output[offset + column] = __fmul_rn(__fsub_rn(input[offset + column], mean), inverse);
    }
}

// layer_norm_store writes one value of a modulated row as its output holds it: F32, or BF16 into tensor-core staging.
__device__ __forceinline__ void layer_norm_store(float * output, float value) {
    *output = value;
}

__device__ __forceinline__ void layer_norm_store(unsigned short * output, float value) {
    *output = bf16_pack(value);
}

// layer_norm_modulated is a normalized value with its channel's modulation: n*scale + shift, or n + n*scale + shift
// where adaptive.
__device__ __forceinline__ float layer_norm_modulated(float normalized, float scale, float shift, unsigned int adaptive) {
    const float scaled = __fmul_rn(normalized, scale);
    return __fadd_rn(adaptive != 0u ? __fadd_rn(normalized, scaled) : scaled, shift);
}

// layer_norm_modulate_row is layer_norm_f32's row with the per-channel modulation fused into its write-back, shared by
// layer_norm_modulate_f32 and layer_norm_modulate_bf16_f32 so a row staged as BF16 is the F32 row packed. A thread holds
// its values in registers where the row is at most NORM_ROW_VALUES times blockDim.x wide and reads them in strides
// otherwise; both sum the same columns in the same order and round each step alike, so the two read a row to the same
// bits. The variance and epsilon are added in one fused step, as the strided kernel was compiled for the exact suites
// recorded on it.
template <typename Output>
__device__ __forceinline__ void layer_norm_modulate_row(
        const float * input,
        const float * scale_vector,
        const float * shift_vector,
        Output * output,
        unsigned int width,
        float epsilon,
        unsigned int adaptive,
        float * partial) {
    const float reciprocal = approximate_reciprocal((float) width);
    if (width <= NORM_ROW_VALUES * blockDim.x) {
        float centered[NORM_ROW_VALUES];
        float sum = 0.0f;
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            centered[index] = column < width ? input[column] : 0.0f;
            sum = __fadd_rn(sum, centered[index]);
        }
        const float mean = __fmul_rn(block_sum_f32(sum, partial), reciprocal);
        float sum_squares = 0.0f;
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            if (threadIdx.x + index * blockDim.x < width) {
                centered[index] = __fsub_rn(centered[index], mean);
                sum_squares = __fmaf_rn(centered[index], centered[index], sum_squares);
            }
        }
        const float inverse = rsqrtf(__fmaf_rn(block_sum_f32(sum_squares, partial), reciprocal, epsilon));
#pragma unroll
        for (unsigned int index = 0; index < NORM_ROW_VALUES; ++index) {
            const unsigned int column = threadIdx.x + index * blockDim.x;
            if (column >= width) {
                break;
            }
            layer_norm_store(output + column, layer_norm_modulated(
                __fmul_rn(centered[index], inverse), scale_vector[column], shift_vector[column], adaptive));
        }
        return;
    }
    float sum = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        sum = __fadd_rn(sum, input[column]);
    }
    const float mean = __fmul_rn(block_sum_f32(sum, partial), reciprocal);
    float sum_squares = 0.0f;
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        const float centered = __fsub_rn(input[column], mean);
        sum_squares = __fmaf_rn(centered, centered, sum_squares);
    }
    const float inverse = rsqrtf(__fmaf_rn(block_sum_f32(sum_squares, partial), reciprocal, epsilon));
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        layer_norm_store(output + column, layer_norm_modulated(
            __fmul_rn(__fsub_rn(input[column], mean), inverse), scale_vector[column], shift_vector[column], adaptive));
    }
}

// layer_norm_modulate_f32: layer_norm_f32 with the per-channel modulation
// epilogue fused into the write-back pass (layer_norm_modulate_row).
// adaptive != 0: out = n + n*scale + shift (adaptive shift-scale);
// adaptive == 0: out = n*scale + shift (affine norm).
extern "C" __global__ void layer_norm_modulate_f32(
        const float * input,
        const float * scale_vector,
        const float * shift_vector,
        float * output,
        unsigned int width,
        unsigned int rows,
        float epsilon,
        unsigned int adaptive) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = (size_t) row * width;
    __shared__ float partial[256];
    layer_norm_modulate_row(input + offset, scale_vector, shift_vector, output + offset, width, epsilon, adaptive, partial);
}

// layer_norm_modulate_bf16_f32 emits the modulated layer-norm row directly as
// BF16 into tensor-core staging so following BF16 projections skip f32_to_bf16.
extern "C" __global__ void layer_norm_modulate_bf16_f32(
        const float * input,
        const float * scale_vector,
        const float * shift_vector,
        unsigned short * output,
        unsigned int width,
        unsigned int rows,
        float epsilon,
        unsigned int adaptive) {
    const unsigned int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const size_t offset = (size_t) row * width;
    __shared__ float partial[256];
    layer_norm_modulate_row(input + offset, scale_vector, shift_vector, output + offset, width, epsilon, adaptive, partial);
}

extern "C" __global__ void softmax_f32(
        const float * input,
        float * output,
        unsigned int width,
        unsigned int rows) {
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    float maximum = input[offset];
    for (unsigned int column = 1; column < width; ++column) {
        maximum = fmaxf(maximum, input[offset + column]);
    }
    float sum = 0.0f;
    for (unsigned int column = 0; column < width; ++column) {
        const float value = expf(input[offset + column] - maximum);
        output[offset + column] = value;
        sum += value;
    }
    for (unsigned int column = 0; column < width; ++column) {
        output[offset + column] /= sum;
    }
}

// causal_softmax_batched_f32: independent square causal matrices.
extern "C" __global__ void causal_softmax_batched_f32(
        const float * scores,
        float * probabilities,
        unsigned int batches,
        unsigned int rows) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int count = batches * rows;
    if (index >= count) return;
    const unsigned int row = index % rows;
    const unsigned int offset = index * rows;
    const unsigned int keys = row + 1;
    float maximum = scores[offset];
    for (unsigned int column = 1; column < keys; ++column) {
        maximum = fmaxf(maximum, scores[offset + column]);
    }
    float sum = 0.0f;
    for (unsigned int column = 0; column < keys; ++column) {
        const float value = expf(scores[offset + column] - maximum);
        probabilities[offset + column] = value;
        sum += value;
    }
    for (unsigned int column = 0; column < keys; ++column) {
        probabilities[offset + column] /= sum;
    }
    for (unsigned int column = keys; column < rows; ++column) {
        probabilities[offset + column] = 0.0f;
    }
}

// reduce_gqa_heads_f32: sum query-head gradients into KV-head storage.
extern "C" __global__ void reduce_gqa_heads_f32(
        const float * expanded,
        float * reduced,
        unsigned int query_heads,
        unsigned int key_value_heads,
        unsigned int elements_per_head,
        unsigned int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned int key_value_head = index / elements_per_head;
    const unsigned int element = index % elements_per_head;
    const unsigned int group = query_heads / key_value_heads;
    float sum = 0.0f;
    for (unsigned int member = 0; member < group; ++member) {
        const unsigned int head = key_value_head * group + member;
        sum += expanded[head * elements_per_head + element];
    }
    reduced[index] = sum;
}

// f32_row_dots adds one thread's share of an F32 weight row's dot with each of columns input columns to sums.
//   - input column c starts at input + c * inner, and SPAN >= columns
//   - the row, the input and inner keep 16-byte alignment => the thread takes every threads-th quad of weights from quad thread, read 16 bytes at a time
//   - otherwise the thread takes every threads-th weight from weight thread
template <unsigned int SPAN>
__device__ __forceinline__ void f32_row_dots(
        const float * weights, const float * input, unsigned int inner, unsigned int thread, unsigned int threads,
        unsigned int columns, float * sums) {
    if (((reinterpret_cast<size_t>(weights) | reinterpret_cast<size_t>(input)) & (sizeof(float4) - 1)) == 0 &&
            inner % F32_QUAD_WIDTH == 0) {
        const unsigned int quads = inner / F32_QUAD_WIDTH;
        for (unsigned int turn = thread; turn < quads; turn += ROW_READS_IN_FLIGHT * threads) {
            // The reads of ROW_READS_IN_FLIGHT quads are issued before any is used, so they are in flight together.
            float4 weight[ROW_READS_IN_FLIGHT];
            #pragma unroll
            for (unsigned int read = 0; read < ROW_READS_IN_FLIGHT; ++read) {
                const unsigned int quad = turn + read * threads;
                weight[read] = quad < quads ? load_f32x4(weights + F32_QUAD_WIDTH * quad) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (unsigned int read = 0; read < ROW_READS_IN_FLIGHT; ++read) {
                const unsigned int quad = turn + read * threads;
                #pragma unroll
                for (unsigned int column = 0; column < SPAN; ++column) {
                    if (column < columns && quad < quads) {
                        const float4 x = load_f32x4(input + (size_t) column * inner + F32_QUAD_WIDTH * quad);
                        const float4 w = weight[read];
                        sums[column] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
                    }
                }
            }
        }
        return;
    }
    for (unsigned int index = thread; index < inner; index += threads) {
        const float weight = weights[index];
        #pragma unroll
        for (unsigned int column = 0; column < SPAN; ++column) {
            if (column < columns) sums[column] += weight * input[(size_t) column * inner + index];
        }
    }
}
