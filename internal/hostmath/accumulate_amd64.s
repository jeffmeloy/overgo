#include "textflag.h"

// Four SSE vectors per group. Unaligned loads handle arbitrary dilations.
// Keep the multiply and add separate as in the scalar convolution.
TEXT ·accumulate16(SB), NOSPLIT, $0-28
    MOVQ dst+0(FP), DI
    MOVQ src+8(FP), SI
    MOVQ groups+16(FP), CX
    MOVSS weight+24(FP), X0
    SHUFPS $0, X0, X0
loop:
    MOVUPS (SI), X1
    MOVUPS 16(SI), X2
    MOVUPS 32(SI), X3
    MOVUPS 48(SI), X4
    MULPS X0, X1
    MULPS X0, X2
    MULPS X0, X3
    MULPS X0, X4
    MOVUPS (DI), X5
    MOVUPS 16(DI), X6
    MOVUPS 32(DI), X7
    MOVUPS 48(DI), X8
    ADDPS X5, X1
    ADDPS X6, X2
    ADDPS X7, X3
    ADDPS X8, X4
    MOVUPS X1, (DI)
    MOVUPS X2, 16(DI)
    MOVUPS X3, 32(DI)
    MOVUPS X4, 48(DI)
    ADDQ $64, SI
    ADDQ $64, DI
    DECQ CX
    JNZ loop
    RET
