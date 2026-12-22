// A projection ends in one GELU span or adjacent gate and up spans. Single-stream blocks
// also put their attention output before the activated span in each row.
extern "C" __global__ void packed_feed_f32(
        const float * packed, const float * attention, float * output,
        unsigned stride, unsigned width, unsigned prefix, unsigned spans,
        float cubic, float inner, float half_scale, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / (width + prefix);
    const unsigned col = i - row * (width + prefix);
    if (col < prefix) {
        output[i] = attention[row * prefix + col];
    } else {
        const size_t at = (size_t)row * stride + (stride - spans * width) + (col - prefix);
        output[i] = spans == 1 ? gelu_tanh_exact_value(packed[at], cubic, inner, half_scale)
                               : activated_gate_value(packed[at], 1) * packed[at + width];
    }
}
