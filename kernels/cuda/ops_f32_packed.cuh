// A projection ends in adjacent gate and up spans. Single-stream blocks
// also put their attention output before the activated span in each row.
extern "C" __global__ void packed_gate_f32(
        const float * packed, const float * attention, float * output,
        unsigned stride, unsigned width, unsigned prefix, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned row = i / (width + prefix);
    const unsigned col = i - row * (width + prefix);
    if (col < prefix) {
        output[i] = attention[row * prefix + col];
    } else {
        const size_t at = (size_t)row * stride + (stride - 2 * width) + (col - prefix);
        output[i] = activated_gate_value(packed[at], 1) * packed[at + width];
    }
}
