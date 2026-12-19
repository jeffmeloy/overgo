// Package ggml is the home of the magnitudes ggml's codebook quantizers skip a group below, as llama.cpp
// 42fc243060709331ff9b158a9ed2cbe37219ae83's ggml/src/ggml-quants.c defines them: an encoding matches ggml's byte for
// byte only where a group is skipped at the same magnitude. It declares constants alone, the format's definitions.
package ggml

const (
	// GroupMaxEps is GROUP_MAX_EPS, 1e-15f: the IQ2_XXS and IQ2_XS quantizers skip a group whose greatest magnitude is
	// below it.
	GroupMaxEps = 1e-15
	// GroupMaxEpsIQ3XXS is GROUP_MAX_EPS_IQ3_XXS, 1e-8f: the IQ3_XXS quantizer skips a group whose greatest magnitude
	// is below it.
	GroupMaxEpsIQ3XXS = 1e-8
)
