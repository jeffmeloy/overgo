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

// The history supplies every tap. Widen neighboring samples together,
// retaining the serial channel and tap order in each double-precision sum.
// func causal16(dst, src, weights *float32, channels, length, taps, blocks int, bias float64)
TEXT ·causal16(SB), NOSPLIT, $0-64
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ weights+16(FP), BX
	MOVQ length+32(FP), R8
	MOVQ taps+40(FP), R9
	MOVQ blocks+48(FP), R10
	VBROADCASTSD bias+56(FP), Z5
block:
	VXORPD Z0, Z0, Z0
	VXORPD Z1, Z1, Z1
	MOVQ SI, R11
	MOVQ BX, R12
	MOVQ channels+24(FP), CX
channel:
	XORQ AX, AX
tap:
	VBROADCASTSS (R12), Y2
	VCVTPS2PD Y2, Z2
	VCVTPS2PD (R11)(AX*4), Z3
	VCVTPS2PD 32(R11)(AX*4), Z4
	VMULPD Z2, Z3, Z3
	VMULPD Z2, Z4, Z4
	VADDPD Z3, Z0, Z0
	VADDPD Z4, Z1, Z1
	ADDQ $4, R12
	INCQ AX
	CMPQ AX, R9
	JLT tap
	LEAQ (R11)(R8*4), R11
	DECQ CX
	JNZ channel
	VADDPD Z5, Z0, Z0
	VADDPD Z5, Z1, Z1
	VCVTPD2PS Z0, Y0
	VCVTPD2PS Z1, Y1
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	ADDQ $64, DI
	ADDQ $64, SI
	DECQ R10
	JNZ block
	VZEROUPPER
	RET

// Each lane is one independent input row. A float32 product is exact in
// float64. Accumulate in input order and narrow only at the output.
// func project16(dst, packed, w *float32, width int, first, last float64)
TEXT ·project16(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ packed+8(FP), SI
	MOVQ w+16(FP), BX
	MOVQ width+24(FP), CX
	VBROADCASTSD first+32(FP), Z0
	VMOVAPD Z0, Z1
	VBROADCASTSD last+40(FP), Z5
loop:
	VCVTPS2PD (SI), Z3
	VCVTPS2PD 32(SI), Z4
	VBROADCASTSS (BX), Y2
	VCVTPS2PD Y2, Z2
	VFMADD231PD Z2, Z3, Z0
	VFMADD231PD Z2, Z4, Z1
	ADDQ $64, SI
	ADDQ $4, BX
	DECQ CX
	JNZ loop
	VADDPD Z5, Z0, Z0
	VADDPD Z5, Z1, Z1
	VCVTPD2PS Z0, Y0
	VCVTPD2PS Z1, Y1
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VZEROUPPER
	RET

// Match dot4's float32 rounding after both the product and the sum.
// func project16F32(dst, packed, w *float32, width int)
TEXT ·project16F32(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ packed+8(FP), SI
	MOVQ w+16(FP), BX
	MOVQ width+24(FP), CX
	VXORPS Z0, Z0, Z0
loop:
	VBROADCASTSS (BX), Z1
	VMULPS (SI), Z1, Z1
	VADDPS Z1, Z0, Z0
	ADDQ $64, SI
	ADDQ $4, BX
	DECQ CX
	JNZ loop
	VMOVUPS Z0, (DI)
	VZEROUPPER
	RET
