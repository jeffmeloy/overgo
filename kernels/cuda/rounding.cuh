// rounding.cuh: the fast-math steps a kernel writes out so that each names its rounding (kernels/manifest.json
// roundedFunctions). The driver compiles PTX when it loads it and may fuse a product into a following sum or difference
// that names no rounding of its own, choosing by the shape of the code around it: once layer_norm_modulate_f32 held a row
// in registers (835d439d4) it fused the row mean into each centred value and moved Unlimited-OCR's exact suite
// (ocr-determinism). A step written with __fadd_rn, __fsub_rn, __fmul_rn or __fmaf_rn compiles to that step alone, so
// a rounded kernel is written to the rounding it compiled to, a fused step as __fmaf_rn, and no driver can choose another.
// Included by the fast-math modules (ops_f32.cu, strata_native.cu), whose division is div.approx.
#pragma once

// approximate_reciprocal is 1/x as -use_fast_math divides by x: div.approx.ftz.f32 is x's approximate reciprocal times
// the dividend, and a fast-math 1/x is that reciprocal alone (rcp.approx.ftz.f32), so the product with it is rounded
// where written. It is left to the compiler to place, as the division was.
__device__ __forceinline__ float approximate_reciprocal(float x) {
    return 1.0f / x;
}

// approximate_quotient is dividend / divisor as -use_fast_math computes it, the product with the approximate reciprocal
// rounded.
__device__ __forceinline__ float approximate_quotient(float dividend, float divisor) {
    return __fmul_rn(dividend, approximate_reciprocal(divisor));
}

// approximate_exp_negated is e^-x as -use_fast_math computes expf(-x), 2 to the power of x times -log2(e), the product
// rounded.
__device__ __forceinline__ float approximate_exp_negated(float x) {
    return exp2f(__fmul_rn(x, -1.44269504088896340736f));
}

// approximate_log is ln(x) as -use_fast_math computes logf, log2(x) times ln 2, the product rounded.
__device__ __forceinline__ float approximate_log(float x) {
    return __fmul_rn(log2f(x), 0.693147180559945309417f);
}

// approximate_pow is x to the power y as -use_fast_math computes powf, 2 to the power of log2(x) times y, the product
// rounded.
__device__ __forceinline__ float approximate_pow(float x, float y) {
    return exp2f(__fmul_rn(log2f(x), y));
}

// rms_inverse is an RMS norm's reciprocal root mean square from a row's summed squares and its count of values: the
// mean square and epsilon added in one fused step, as every fast-math RMS-norm row compiled (ops_f32_norms.cuh's,
// strata_native's).
__device__ __forceinline__ float rms_inverse(float sum_squares, float count, float epsilon) {
    return rsqrtf(__fmaf_rn(sum_squares, approximate_reciprocal(count), epsilon));
}
