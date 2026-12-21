//go:build modeltest

package inference

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"testing"

	"overgo/internal/mediatest"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/recipe"
	"overgo/internal/sequencescore"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// holdScoresPin holds scored, the device's scores of one request, to their exact pin on the card's numeric environment,
// recorded where they agree with reference as the test compares them, by at most gap a token: the tests had scored the
// live store's smallest local servable GGUF (store-pins/reasons-first).
func holdScoresPin(t *testing.T, scored []sequencescore.Score, reference string, gap float64) {
	t.Helper()
	var encoded []byte
	for _, score := range scored {
		encoded = binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint64(encoded, score.Tokens), math.Float64bits(score.LogProbability))
	}
	digest := sha256.Sum256(encoded)
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/inference.json", "inference/"+t.Name(), hex.EncodeToString(digest[:]), mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: reference, Gap: fmt.Sprintf("at most %.3g nats a token", gap), Holds: !t.Failed()}
	})
}

// scoringParityRequest is one scoring request the parity tests put to
// two runners or two paths.
type scoringParityRequest struct {
	name       string
	prompt     string
	candidates []string
}

// scoringParityRequests picks the requests a model's domain makes
// meaningful: a model with a scoring prefix (a DNA tokenizer) scores a
// sequence from it, where English text is out of its domain and its
// half-precision noise says nothing; a text model scores a long prompt
// with letter and phrase candidates.
func scoringParityRequests(runner *Runner, sentences int) []scoringParityRequest {
	if prefix := runner.ScoringPrefix(); prefix != "" {
		return []scoringParityRequest{
			{"sequence from the scoring prefix", prefix, []string{strings.Repeat("ACGTTGCA", 40)}},
		}
	}
	sentence := "The committee met on Tuesday to review the harbor survey and the bridge tender's log. "
	prompt := strings.Repeat(sentence, sentences) + "\nAnswer:"
	return []scoringParityRequest{
		{"long prompt, letters", prompt, []string{" A", " B", " C"}},
		{"long prompt, phrases", prompt, []string{" the kitchen counter", " under the guest bed", " in the hall closet"}},
	}
}

// openParityRunner opens a local model under a residency, taking the
// decode session policy the model's plan accepts.
func openParityRunner(t *testing.T, path string, residency recipe.ResidencyPolicy) *Runner {
	t.Helper()
	var lastErr error
	for _, session := range []modelrecipe.DecodeSessionPolicy{modelrecipe.DecodeSessionCapacity, modelrecipe.DecodeSessionRequest} {
		loaded, err := servingtest.ResolveActiveGGUFWithPolicy(t, path, recipe.PlacementHybrid, session, residency)
		if err != nil {
			lastErr = err
			continue
		}
		runner, err := OpenWithProgram(t.Context(), &loaded, OpenOptions{})
		if err != nil {
			lastErr = err
			continue
		}
		t.Cleanup(func() { _ = runner.Close() })
		return runner
	}
	t.Fatal(lastErr)
	return nil
}

func TestContinuationScoringMatchesReferenceBackend(t *testing.T) {
	path := modeltest.GGUF(t, "llama")
	// The host-reference residency runs every operator on the CPU
	// reference backend; the device runner scores through its kernels.
	// The two must agree on a long single sequence from the model's
	// scoring prefix (the DNA suite's shape) and on a choice prompt.
	reference := openParityRunner(t, path, recipe.ResidencyHostReference)
	device := openParityRunner(t, path, recipe.ResidencyHybridNative)
	// The reference backend runs the model on the CPU, so its prompt is
	// short; the device paths' test takes the long one.
	for _, request := range scoringParityRequests(device, 4) {
		t.Run(request.name, func(t *testing.T) {
			want := testcheck.Must(reference.ScoreContinuations(t.Context(), request.prompt, request.candidates))(t)
			got := testcheck.Must(device.ScoreContinuations(t.Context(), request.prompt, request.candidates))(t)
			largest := 0.0
			for index := range request.candidates {
				delta := math.Abs(want[index].LogProbability - got[index].LogProbability)
				largest = max(largest, delta/float64(want[index].Tokens))
				t.Logf("candidate %d tokens=%d reference=%.4f device=%.4f delta=%.3g", index, want[index].Tokens, want[index].LogProbability, got[index].LogProbability, delta)
				if want[index].Tokens != got[index].Tokens || delta > 5e-2*float64(want[index].Tokens) {
					t.Fatalf("candidate %d: reference %+v, device %+v", index, want[index], got[index])
				}
			}
			holdScoresPin(t, got, "the host-reference residency's scores of the same request, every operator on the CPU reference backend", largest)
		})
	}
}

// TestContinuationScoringPathsAgreeOnAModel: the device-cache scoring
// path and the host-cache path agree on a real model, at native
// precision, on a long prompt with multi-token candidates and on a long
// single sequence scored from the model's scoring prefix (the DNA
// suite's shape). The hermetic fixture test holds the same parity on a toy
// model; this one holds it where the numbers are recorded.
func TestContinuationScoringPathsAgreeOnAModel(t *testing.T) {
	path := modeltest.GGUF(t, "llama")
	runner := openParityRunner(t, path, recipe.ResidencyHybridNative)
	if !runner.hasPreloadedWeights() || !runner.forwardProgram().PersistentDeviceCache() {
		t.Skip("model holds no resident device cache")
	}
	for _, request := range scoringParityRequests(runner, 60) {
		t.Run(request.name, func(t *testing.T) {
			promptIDs, continuations, err := runner.continuationTokens(request.prompt, request.candidates, false)
			testcheck.NoError(t, err)
			runner.mu.Lock()
			defer runner.mu.Unlock()
			host := testcheck.Must(heldForTest(runner).scoreContinuationsHostLocked(t.Context(), promptIDs, continuations))(t)
			device := testcheck.Must(heldForTest(runner).scoreContinuationsDeviceLocked(t.Context(), promptIDs, continuations))(t)
			largest := 0.0
			for index := range continuations {
				delta := math.Abs(host[index].LogProbability - device[index].LogProbability)
				largest = max(largest, delta/float64(host[index].Tokens))
				t.Logf("candidate %d tokens=%d host=%.4f device=%.4f delta=%.3g", index, host[index].Tokens, host[index].LogProbability, device[index].LogProbability, delta)
				// The host path prefills a longer candidate through the
				// tensor-core GEMM while the device path decodes it a token at
				// a time through the F32 kernels; at native precision they
				// differ by a few hundredths of a nat per token, and a wrong
				// alignment would differ by whole nats.
				if host[index].Tokens != device[index].Tokens || delta > 5e-2*float64(host[index].Tokens) {
					t.Fatalf("candidate %d: host %+v, device %+v", index, host[index], device[index])
				}
			}
			holdScoresPin(t, device, "the host-cache path's scores of the same request on the same runner", largest)
		})
	}
}
