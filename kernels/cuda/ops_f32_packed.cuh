// A projection ends in one GELU span or adjacent gate and up spans. Single-stream blocks
// also put their attention output before the activated span in each row.
extern "C" __global__ void packed_feed_f32(
        const float * packed, const float * attention, const float * adapter, const float * bias, float * output,
        unsigned stride, unsigned width, unsigned prefix, unsigned spans,
        float cubic, float inner, float half_scale, unsigned count, unsigned narrow,
        float input_scale, float output_scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / (width + prefix);
    const unsigned col = i - row * (width + prefix);
    float result;
    if (col < prefix) {
        result = attention[row * prefix + col];
    } else {
        const size_t at = (size_t)row * stride + (stride - spans * width) + (col - prefix);
        if (spans == 1) {
            result = gelu_tanh_exact_value(packed[at], cubic, inner, half_scale);
        } else {
            // Scale before SiLU and after the gate product, as in the unfused graph.
            float gate = projection_value(packed, at, narrow);
            float up = projection_value(packed, at + width, narrow);
            if (bias) {
                gate = __fadd_rn(gate, bias[col]);
                up = __fadd_rn(up, bias[col + width]);
                output[i] = __fmul_rn(silu_native_value(gate), up);
                return;
            }
            if (adapter) {
                gate = __fadd_rn(gate, adapter[at]);
                up = __fadd_rn(up, adapter[at + width]);
            }
            gate = __fmul_rn(gate, input_scale);
            up = __fmul_rn(up, input_scale);
            result = __fmul_rn(__fmul_rn(activated_gate_value(gate, 1), up), output_scale);
        }
    }
    // Mode 2 includes the following projection's activation conversion.
    if (narrow == 2) reinterpret_cast<__half *>(output)[i] = __float2half_rn(result);
    else output[i] = result;
}

// A warp owns one head. Fold the upper lanes first as in block_sum_f32.
extern "C" __global__ void packed_heads_f32(
        const float * packed, const float * weight, const float * adapter, const float * bias, float * output,
        unsigned stride, unsigned step, unsigned heads, float epsilon, unsigned rows, unsigned narrow) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    const size_t at = (size_t)(row / heads) * stride + (row % heads) * step + lane;
    if (bias) {
        const unsigned col = (row % heads) * step + lane;
        float a = __fadd_rn(packed[at], bias[col]);
        float b = __fadd_rn(packed[at + 32], bias[col + 32]);
        if (epsilon > 0) {
            float sum = __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b));
            for (unsigned offset = 16; offset; offset >>= 1)
                sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
            const float inverse = rms_inverse(__shfl_sync(0xffffffff, sum, 0), 64.f, epsilon);
            a = __fmul_rn(a, inverse);
            b = __fmul_rn(b, inverse);
        }
        output[row * 64 + lane] = a;
        output[row * 64 + lane + 32] = b;
        return;
    }
    auto fetch = [&](size_t i) {
        const float v = projection_value(packed, i, narrow);
        return adapter ? __fadd_rn(v, adapter[i]) : v;
    };
    const float a = fetch(at), b = fetch(at + 32), c = fetch(at + 64), d = fetch(at + 96);
    float * y = output + row * 128 + lane;
    if (!weight) {
        y[0] = a;
        y[32] = b;
        y[64] = c;
        y[96] = d;
        return;
    }
    const float ac = __fadd_rn(__fmul_rn(a, a), __fmul_rn(c, c));
    const float bd = __fadd_rn(__fmul_rn(b, b), __fmul_rn(d, d));
    float sum = __fadd_rn(ac, bd);
    for (unsigned offset = 16; offset; offset >>= 1)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffff, sum, offset));
    const float inverse = rms_inverse(__shfl_sync(0xffffffff, sum, 0), 128.f, epsilon);
    y[0]  = __fmul_rn(__fmul_rn(a, inverse), weight[lane]);
    y[32] = __fmul_rn(__fmul_rn(b, inverse), weight[lane + 32]);
    y[64] = __fmul_rn(__fmul_rn(c, inverse), weight[lane + 64]);
    y[96] = __fmul_rn(__fmul_rn(d, inverse), weight[lane + 96]);
}

// Apply the packed per-channel scale and shift from group_norm_native_f32.
extern "C" __global__ void group_norm_apply_f32(
        const float * input, const float * affine, float * output, unsigned channels, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned c = i % channels;
    output[i] = fmaf(affine[2*c], input[i], affine[2*c+1]);
}

// Combine weighted RMS with a per-channel gated update. A null residual
// denotes self-modulation, so the normalized row never leaves registers.
extern "C" __global__ void gated_rms_f32(
        const float * input, const float * weight, const float * gate,
        const float * residual, float * output, unsigned width, float epsilon) {
    const size_t row = (size_t)blockIdx.x * width;
    float value[NORM_ROW_VALUES];
    float sum = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < NORM_ROW_VALUES; ++i) {
        const unsigned col = threadIdx.x + i * blockDim.x;
        if (col < width) {
            value[i] = input[row + col];
            sum = __fmaf_rn(value[i], value[i], sum);
        }
    }
    __shared__ float partial[256];
    const float inv = rms_inverse(block_sum_f32(sum, partial), (float)width, epsilon);
#pragma unroll
    for (unsigned i = 0; i < NORM_ROW_VALUES; ++i) {
        const unsigned col = threadIdx.x + i * blockDim.x;
        if (col < width) {
            const float h = __fmul_rn(__fmul_rn(value[i], inv), weight[col]);
            const float base = residual ? residual[row + col] : h;
            output[row + col] = __fadd_rn(base, __fmul_rn(h, gate[col]));
        }
    }
}

// Z-Image supplies separate gate and up projections to the same ConvRot quantizer.
extern "C" __global__ void quantize_int8_convrot_swiglu_columns_f32(
        const float * gate, const float * up, signed char * output, float * scale,
        unsigned int inner, unsigned int columns) {
    int8_quantize_columns<INT8_QUANTIZE_SWIGLU>(gate, up, nullptr, nullptr, 0u, 0.0f, output, scale, inner, columns);
}

// One block shares the rotation of a token across all its 128-wide heads.
// Each lane reads two pairs, 64 channels apart. Sum the even and odd
// channels separately to reproduce packed_heads_f32's reduction order.
extern "C" __global__ void packed_rotary_f32(
        const float * packed, const float * weight,
        const unsigned * pos0, const unsigned * pos1, const unsigned * pos2, const unsigned * pos3,
        float * output, unsigned c0, unsigned c1, unsigned heads,
        unsigned stride, unsigned step, float base, float epsilon, unsigned narrow) {
    const unsigned token = blockIdx.x;
    __shared__ float2 rotation[64];
    if (threadIdx.x < 64) {
        const unsigned pair = threadIdx.x;
        const unsigned p0 = c0 / 2, p1 = (c0 + c1) / 2;
        const unsigned pos = pair < p0 ? pos0[token] : pair < p1 ? pos1[token] :
                             pos3 && pair >= 48 ? pos3[token] : pos2[token];
        const unsigned local = pair < p0 ? pair : pair < p1 ? pair - p0 : pos3 ? pair % 16 : pair - p1;
        const unsigned width = pair < p0 ? c0 : pair < p1 ? c1 : pos3 ? 32 : 128 - c0 - c1;
        const float theta = (float)pos * powf(base, -2.0f * (float)local / (float)width);
        float s, c;
        sincosf(theta, &s, &c);
        rotation[pair] = make_float2(s, c);
    }
    __syncthreads();
    const unsigned lane = threadIdx.x % 32;
    const unsigned i = lane * 2;
    const float2 lo = rotation[lane], hi = rotation[lane + 32];
    for (unsigned head = threadIdx.x / 32; head < heads; head += blockDim.x / 32) {
        const size_t at = (size_t)token * stride + head * step + i;
        const float a = projection_value(packed, at, narrow), b = projection_value(packed, at + 1, narrow);
        const float c = projection_value(packed, at + 64, narrow), d = projection_value(packed, at + 65, narrow);
        float even = __fadd_rn(__fmul_rn(a, a), __fmul_rn(c, c));
        float odd = __fadd_rn(__fmul_rn(b, b), __fmul_rn(d, d));
        for (unsigned offset = 16; offset; offset >>= 1) {
            even = __fadd_rn(even, __shfl_down_sync(0xffffffff, even, offset));
            odd = __fadd_rn(odd, __shfl_down_sync(0xffffffff, odd, offset));
        }
        const float sum = __shfl_sync(0xffffffff, __fadd_rn(even, odd), 0);
        const float inverse = rms_inverse(sum, 128.f, epsilon);
        float * y = output + ((size_t)token * heads + head) * 128 + i;
        const float2 low = rope_rotated(__fmul_rn(__fmul_rn(a, inverse), weight[i]),
                            __fmul_rn(__fmul_rn(b, inverse), weight[i+1]), lo.x, lo.y);
        const float2 high = rope_rotated(__fmul_rn(__fmul_rn(c, inverse), weight[i+64]),
                             __fmul_rn(__fmul_rn(d, inverse), weight[i+65]), hi.x, hi.y);
        y[0] = low.x;
        y[1] = low.y;
        y[64] = high.x;
        y[65] = high.y;
    }
}

// Return cuDNN's planar output to channel-innermost storage in one pass.
extern "C" __global__ void transpose_bias_f32(
        const float * input, const float * bias, float * output, unsigned width, unsigned rows, unsigned count) {
    transpose_2d<true>(input, bias, output, width, rows, count);
}

// A token shares the sine and cosine tables across all heads. Pair
// the first two spans and leave the trailing channels unchanged. Keep
// the multiply and add roundings of the separate graph operations.
extern "C" __global__ void partial_rotary_f32(
        const float * input, const float * cosine, const float * sine, float * output,
        unsigned width, unsigned heads, unsigned pairs, unsigned count, unsigned round_products) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned channel = i % width;
    if (channel >= 2 * pairs) {
        output[i] = input[i];
        return;
    }
    const bool first = channel < pairs;
    const unsigned pos = (i / width / heads) * pairs + (first ? channel : channel - pairs);
    float a = __fmul_rn(input[i], cosine[pos]);
    float b = __fmul_rn(input[first ? i + pairs : i - pairs], sine[pos]);
    if (round_products) {
        a = bf16_rounded(a);
        b = bf16_rounded(b);
    }
    output[i] = first ? __fsub_rn(a, b) : __fadd_rn(b, a);
}

// Keep the Welford input in cuDNN's channel planes. Each thread owns
// one element, with the same affine rounding as group_norm_apply_f32.
extern "C" __global__ void silu_native_planar_f32(
        float * planes, const float * affine, unsigned tokens, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned c = i / tokens;
    planes[i] = silu_native_value(fmaf(affine[2*c], planes[i], affine[2*c+1]));
}
