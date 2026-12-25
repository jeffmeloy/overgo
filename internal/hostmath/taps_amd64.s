//go:build amd64

#include "textflag.h"

// TAP adds tap J, the row at ROW times WEIGHT, to the 64 sums in Z0 to Z3. The product is rounded before the sum, as
// the scalar loop rounds it.
#define TAP(ROW, WEIGHT) \
	VMULPS (ROW)(AX*1), WEIGHT, Z4; \
	VMULPS 64(ROW)(AX*1), WEIGHT, Z5; \
	VMULPS 128(ROW)(AX*1), WEIGHT, Z6; \
	VMULPS 192(ROW)(AX*1), WEIGHT, Z7; \
	VADDPS Z4, Z0, Z0; \
	VADDPS Z5, Z1, Z1; \
	VADDPS Z6, Z2, Z2; \
	VADDPS Z7, Z3, Z3

// ROWAT points ROW at the source J of offsets.
#define ROWAT(J, ROW) \
	MOVQ (8*(J))(BX), ROW; \
	LEAQ (SI)(ROW*4), ROW

// func accumulateTaps8(dst, src *float32, offsets *int, weights *float32, groups int)
TEXT ·accumulateTaps8(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ offsets+16(FP), BX
	MOVQ weights+24(FP), AX
	MOVQ groups+32(FP), CX
	VBROADCASTSS (AX), Z8
	VBROADCASTSS 4(AX), Z9
	VBROADCASTSS 8(AX), Z10
	VBROADCASTSS 12(AX), Z11
	VBROADCASTSS 16(AX), Z12
	VBROADCASTSS 20(AX), Z13
	VBROADCASTSS 24(AX), Z14
	VBROADCASTSS 28(AX), Z16
	ROWAT(1, DX)
	ROWAT(2, R8)
	ROWAT(3, R9)
	ROWAT(4, R10)
	ROWAT(5, R11)
	ROWAT(6, R12)
	ROWAT(7, R13)
	MOVQ (BX), BX
	LEAQ (SI)(BX*4), SI
	XORQ AX, AX

loop:
	VMOVUPS (DI)(AX*1), Z0
	VMOVUPS 64(DI)(AX*1), Z1
	VMOVUPS 128(DI)(AX*1), Z2
	VMOVUPS 192(DI)(AX*1), Z3
	TAP(SI, Z8)
	TAP(DX, Z9)
	TAP(R8, Z10)
	TAP(R9, Z11)
	TAP(R10, Z12)
	TAP(R11, Z13)
	TAP(R12, Z14)
	TAP(R13, Z16)
	VMOVUPS Z0, (DI)(AX*1)
	VMOVUPS Z1, 64(DI)(AX*1)
	VMOVUPS Z2, 128(DI)(AX*1)
	VMOVUPS Z3, 192(DI)(AX*1)
	ADDQ $256, AX
	DECQ CX
	JNZ loop
	VZEROUPPER
	RET
