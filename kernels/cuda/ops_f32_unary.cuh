// ops_f32_unary.cuh: unary math, L2 norms, state-space convolution and scan, transposes and slices, in ops_f32.cu's order. ops_f32.cu
// includes it once; it compiles only there.

extern "C" __global__ void sigmoid_f32(
        const float * input,
        float * output,
        unsigned int count) {
    sigmoid_elementwise<false>(input, output, count);
}

extern "C" __global__ void sigmoid_bf16_round_f32(
        const float * input,
        float * output,
        unsigned int count) {
    sigmoid_elementwise<true>(input, output, count);
}

extern "C" __global__ void softplus_f32(
        const float * input,
        float * output,
        unsigned int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const float value = input[index];
        output[index] = fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value)));
    }
}

template <bool ROUND>
__device__ __forceinline__ void tanh_elementwise(
		const float * input,
		float * output,
		unsigned int count) {
	const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index < count) {
		output[index] = elementwise_store<ROUND>(tanhf(input[index]));
	}
}

extern "C" __global__ void tanh_f32(
		const float * input,
		float * output,
		unsigned int count) {
    tanh_elementwise<false>(input, output, count);
}

extern "C" __global__ void tanh_bf16_round_f32(
		const float * input,
		float * output,
		unsigned int count) {
    tanh_elementwise<true>(input, output, count);
}

extern "C" __global__ void atan_f32(
		const float * input,
		float * output,
		unsigned int count) {
	const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index < count) {
		output[index] = atanf(input[index]);
	}
}

extern "C" __global__ void exp_f32(
		const float * input,
		float * output,
		unsigned int count) {
	const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
	if (index < count) {
		output[index] = expf(input[index]);
	}
}

extern "C" __global__ void l2_norm_f32(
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
    sum_squares = block_sum_f32(sum_squares, partial);
    const float inverse = approximate_reciprocal(fmaxf(sqrtf(sum_squares), epsilon));
    for (unsigned int column = threadIdx.x; column < width; column += blockDim.x) {
        output[offset + column] = __fmul_rn(input[offset + column], inverse);
    }
}

// l2_norm_backward_f32: VJP of l2_norm_f32 (per row, width columns). With
// inv = 1/max(sqrt(sum(x^2)),eps): unclamped (norm>eps)
// dX = inv*dY - inv^3 * x * (dY.x); clamped (norm<=eps) dX = inv*dY. One thread
// per row; row math in double to mirror the host f64 golden (L2NormBackward).
extern "C" __global__ void l2_norm_backward_f32(
        const float * input,
        const float * grad_output,
        float * grad_input,
        unsigned int width,
        unsigned int rows,
        float epsilon) {
    const unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const unsigned int offset = row * width;
    double sum_squares = 0.0;
    for (unsigned int column = 0; column < width; ++column) {
        const double value = (double)input[offset + column];
        sum_squares = __fma_rn(value, value, sum_squares);
    }
    const double norm = sqrt(sum_squares);
    const double inverse = 1.0 / fmax(norm, (double)epsilon);
    const bool clamped = norm <= (double)epsilon;
    double dot = 0.0;
    if (!clamped) {
        for (unsigned int column = 0; column < width; ++column) {
            dot = __fma_rn((double)grad_output[offset + column], (double)input[offset + column], dot);
        }
    }
    const double inverse_cubed = __dmul_rn(__dmul_rn(inverse, inverse), inverse);
    for (unsigned int column = 0; column < width; ++column) {
        double gradient = __dmul_rn(inverse, (double)grad_output[offset + column]);
        if (!clamped) {
            gradient = __fma_rn(__dmul_rn(inverse_cubed, (double)input[offset + column]), -dot, gradient);
        }
        grad_input[offset + column] = (float)gradient;
    }
}

// depthwise_causal_conv_f32 is the qwen3.5 gated-delta mix's short convolution before its SiLU (hostmath.ShortConvForward
// without the SiLU) over token-major rows [tokens, channels], a thread an output value adding its taps in order:
// output[t][c] = sum_j weights[c][j] * input[t - (kernel - 1) + j][c], inputs before the first token zero. With
// transpose set it is that convolution's VJP with respect to its input: output[t][c] = sum_j weights[c][j] *
// input[t + (kernel - 1) - j][c], inputs past the last token zero.
extern "C" __global__ void depthwise_causal_conv_f32(
        const float * input,
        const float * weights,
        float * output,
        unsigned int channels,
        unsigned int tokens,
        unsigned int kernel,
        unsigned int transpose) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= channels * tokens) {
        return;
    }
    const unsigned int channel = index % channels, token = index / channels;
    float sum = 0.0f;
    for (unsigned int tap = 0; tap < kernel; ++tap) {
        const unsigned int lag = kernel - 1 - tap;
        if (transpose != 0 ? token + lag < tokens : token >= lag) {
            const unsigned int source = transpose != 0 ? token + lag : token - lag;
            sum += weights[channel * kernel + tap] * input[(size_t) source * channels + channel];
        }
    }
    output[index] = sum;
}

extern "C" __global__ void ssm_conv_f32(
        const float * input,
        const float * weights,
        float * output,
        unsigned int window,
        unsigned int channels,
        unsigned int tokens,
        unsigned int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const unsigned int channel = index % channels;
    const unsigned int row = index / channels;
    const unsigned int token = row % tokens;
    const unsigned int sequence = row / tokens;
    const unsigned int kernel_size = window - tokens + 1;
    const unsigned int input_base =
        sequence * window * channels + channel * window + token;
    const unsigned int weight_base = channel * kernel_size;
    float sum = 0.0f;
    for (unsigned int tap = 0; tap < kernel_size; ++tap) {
        sum += input[input_base + tap] * weights[weight_base + tap];
    }
    output[index] = sum;
}

extern "C" __global__ void ssm_scan_f32(
        const float * input_state,
        const float * x,
        const float * dt,
        const float * a,
        const float * beta,
        const float * c,
        float * output,
        unsigned int state_width,
        unsigned int dimension,
        unsigned int heads,
        unsigned int tokens,
        unsigned int sequences,
        unsigned int groups,
        unsigned int a_width) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int count = heads * sequences;
    if (index >= count) {
        return;
    }
    const unsigned int head = index % heads;
    const unsigned int sequence = index / heads;
    const unsigned int group = head / (heads / groups);
    const unsigned int attention_elements =
        dimension * heads * tokens * sequences;
    const unsigned int state_base =
        attention_elements + index * dimension * state_width;
    const unsigned int source_state_base =
        index * dimension * state_width;
    for (unsigned int i = 0; i < dimension * state_width; ++i) {
        output[state_base + i] = input_state[source_state_base + i];
    }
    for (unsigned int token = 0; token < tokens; ++token) {
        float delta = dt[head + heads * (token + tokens * sequence)];
        delta = fmaxf(delta, 0.0f) + log1pf(expf(-fabsf(delta)));
        for (unsigned int inner = 0; inner < dimension; ++inner) {
            const unsigned int x_index =
                inner + dimension * (head + heads * (token + tokens * sequence));
            const float x_delta = x[x_index] * delta;
            float sum = 0.0f;
            for (unsigned int column = 0; column < state_width; ++column) {
                const unsigned int state_index =
                    state_base + inner * state_width + column;
                const unsigned int bc_index = column + state_width *
                    (group + groups * (token + tokens * sequence));
                const float next = output[state_index] *
                    expf(delta * a[(column % a_width) + a_width * head]) +
                    beta[bc_index] * x_delta;
                output[state_index] = next;
                sum += next * c[bc_index];
            }
            output[x_index] = sum;
        }
    }
}

// A planar convolution has one bias per input row of the transpose.
template <bool AddBias>
__device__ __forceinline__ void transpose_2d(
        const float * input,
        const float * bias,
        float * output,
        unsigned int width,
        unsigned int rows,
        unsigned int count) {
    // One 256-thread block per full tile. Each half-warp reads and writes
    // a contiguous row. XOR keeps both shared accesses bank-conflict free.
    if (blockDim.x == 256 && blockIdx.x < count / 256 &&
            width % 16 == 0 && rows % 16 == 0 && count == (unsigned long long)width * rows) {
        __shared__ float tile[16][16];
        const unsigned int row = blockIdx.x / (width / 16) * 16;
        const unsigned int column = blockIdx.x % (width / 16) * 16;
        const unsigned int x = threadIdx.x % 16;
        const unsigned int y = threadIdx.x / 16;
        tile[y][x ^ y] = input[(row + y) * width + column + x];
        __syncthreads();
        const float value = tile[x][x ^ y];
        output[(column + y) * rows + row + x] = AddBias ? __fadd_rn(value, bias[row + x]) : value;
        return;
    }
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const unsigned int old_row = index % rows;
        const unsigned int old_column = index / rows;
        const float value = input[old_column + width * old_row];
        output[index] = AddBias ? __fadd_rn(value, bias[old_row]) : value;
    }
}

extern "C" __global__ void transpose_2d_f32(
        const float * input, float * output, unsigned width, unsigned rows, unsigned count) {
    transpose_2d<false>(input, nullptr, output, width, rows, count);
}

// Half projections stay packed until their individual spans are consumed.
static __device__ __forceinline__ float projection_value(const float * data, size_t i, unsigned narrow) {
    return narrow ? __half2float(reinterpret_cast<const __half *>(data)[i]) : data[i];
}

extern "C" __global__ void group_slice_f32(
        const float * input,
        float * output,
        unsigned int input_width,
        unsigned int offset,
        unsigned int width,
        unsigned int groups,
        unsigned int stride,
        unsigned int count, unsigned narrow) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const unsigned int column = index % width;
        const unsigned int remainder = index / width;
        const unsigned int group = remainder % groups;
        const unsigned int outer = remainder / groups;
        output[index] = projection_value(input, outer * input_width + offset + group * stride + column, narrow);
    }
}

extern "C" __global__ void flat_slice_f32(
        const float * input,
        float * output,
        unsigned int offset,
        unsigned int count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = input[offset + index];
    }
}
