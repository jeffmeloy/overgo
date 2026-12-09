//go:build modeltest

package seq2seq

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestDerivedDimsMatchArtifact: every geometric fact must come out of the
// tensor shapes; the expected values restate the artifact, not the code.
func TestDerivedDimsMatchArtifact(t *testing.T) {
	model := loadArtifactModel(t)
	got := model.Dims
	if got.Vocab != 8192 || got.DModel != 512 || got.Heads != 8 || got.KVHeads != 4 ||
		got.HeadDim != 64 || got.EncoderLayers != 12 || got.DecoderLayers != 8 {
		t.Fatalf("derived dims %+v disagree with artifact", got)
	}
	if got.RopeTheta != 10000 || got.RMSEps != 1e-6 || got.StartToken != 1 || got.EOSToken != 1 {
		t.Fatalf("config facts %+v disagree with artifact config.json", got)
	}
}

// TestEncoderMatchesOracle: parity leg (a).
func TestEncoderMatchesOracle(t *testing.T) {
	oracle := readOracle(t)
	model := loadArtifactModel(t)
	encoded := testcheck.Must(model.Encode(oracle.Src))(t)
	if len(encoded) != len(oracle.EncoderOutF32) {
		t.Fatalf("encoder output %d values, oracle %d", len(encoded), len(oracle.EncoderOutF32))
	}
	rms := relRMS(encoded, oracle.EncoderOutF32)
	t.Logf("encoder vs f32 oracle: max abs diff %g relRMS %g; vs bf16 oracle: max abs diff %g relRMS %g (jax %s)",
		testcheck.MaxAbsDiff(encoded, oracle.EncoderOutF32), rms, testcheck.MaxAbsDiff(encoded, oracle.EncoderOut), relRMS(encoded, oracle.EncoderOut), oracle.JaxVersion)
	if rms > encoderRelRMSTolerance {
		t.Fatalf("encoder relRMS %g exceeds %g", rms, encoderRelRMSTolerance)
	}
}

// TestIncrementalDecodeMatchesOracle: parity leg (b) — teacher-forced
// incremental logits against the oracle; argmax must match the bf16 native
// path exactly (the reference implementation's assertion).
func TestIncrementalDecodeMatchesOracle(t *testing.T) {
	oracle := readOracle(t)
	model := loadArtifactModel(t)
	memory := testcheck.Must(model.Encode(oracle.Src))(t)
	session := testcheck.Must(model.NewDecoder(memory, len(oracle.Src), len(oracle.Tgt)))(t)
	vocab := model.Dims.Vocab
	logits := make([]float32, len(oracle.Tgt)*vocab)
	for pos, token := range oracle.Tgt {
		testcheck.NoError(t, session.Advance(logits[pos*vocab:(pos+1)*vocab], token))
	}
	if len(logits) != len(oracle.LogitsF32) {
		t.Fatalf("logits %d values, oracle %d", len(logits), len(oracle.LogitsF32))
	}
	rms := relRMS(logits, oracle.LogitsF32)
	t.Logf("logits vs f32 oracle: max abs diff %g relRMS %g; vs bf16 oracle: max abs diff %g relRMS %g",
		testcheck.MaxAbsDiff(logits, oracle.LogitsF32), rms, testcheck.MaxAbsDiff(logits, oracle.Logits), relRMS(logits, oracle.Logits))
	if rms > logitsRelRMSTolerance {
		t.Fatalf("logits relRMS %g exceeds %g", rms, logitsRelRMSTolerance)
	}
	got := rowArgmax(logits, len(oracle.Tgt), vocab)
	want := rowArgmax(oracle.Logits, len(oracle.Tgt), vocab)
	for row := range got {
		if got[row] != want[row] {
			t.Fatalf("argmax row %d = %d, bf16 oracle %d", row, got[row], want[row])
		}
	}
}

// TestIncrementalMatchesFullDecode: parity leg (c) — the O(n) incremental
// path against full recompute, BIT-for-bit (both paths share every per-row
// operation; hostmath pins step==full for the causal core).
func TestIncrementalMatchesFullDecode(t *testing.T) {
	oracle := readOracle(t)
	model := loadArtifactModel(t)
	memory := testcheck.Must(model.Encode(oracle.Src))(t)
	full := testcheck.Must(model.DecodeFull(memory, len(oracle.Src), oracle.Tgt))(t)
	session := testcheck.Must(model.NewDecoder(memory, len(oracle.Src), len(oracle.Tgt)))(t)
	vocab := model.Dims.Vocab
	incremental := make([]float32, len(oracle.Tgt)*vocab)
	for pos, token := range oracle.Tgt {
		testcheck.NoError(t, session.Advance(incremental[pos*vocab:(pos+1)*vocab], token))
	}
	for i := range incremental {
		if incremental[i] != full[i] {
			t.Fatalf("incremental[%d] = %g, full recompute %g (max abs diff %g)",
				i, incremental[i], full[i], testcheck.MaxAbsDiff(incremental, full))
		}
	}
	t.Logf("incremental vs full recompute: bit-identical over %d logits", len(incremental))
}

func TestGreedyGenerationStable(t *testing.T) {
	oracle := readOracle(t)
	model := loadArtifactModel(t)
	first := testcheck.Must(executeGenerationStages(model, oracle.Src, 8))(t)
	if len(first) > 8 {
		t.Fatalf("generation produced %d tokens beyond the limit", len(first))
	}
	for i, token := range first {
		if token < 0 || token >= model.Dims.Vocab {
			t.Fatalf("generated token %d at %d outside vocab %d", token, i, model.Dims.Vocab)
		}
	}
	second := testcheck.Must(executeGenerationStages(model, oracle.Src, 8))(t)
	if len(second) != len(first) {
		t.Fatalf("greedy generation nondeterministic: %v vs %v", first, second)
	}
	for i := range first {
		if first[i] != second[i] {
			t.Fatalf("greedy generation nondeterministic at %d: %v vs %v", i, first, second)
		}
	}
	t.Logf("greedy generation: %d tokens %v", len(first), first)
}
