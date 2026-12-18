//go:build modeltest

package pilot

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestPublishedMemoryReaderMatchesLiveUpstreamOnSharedInputs checks all
// full-answer scores against the original wrapper in both precisions.
// The first three variants supply a fact. Only native omits the entry.
func TestPublishedMemoryReaderMatchesLiveUpstreamOnSharedInputs(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	const vocab = 248320
	for _, name := range []string{"live-1001bb4d", "live-1001bb4d-f32"} {
		src := testcheck.Must(safetensors.OpenFile(roots.References("xmemtransfer-4e530863", name+".safetensors")))(t)
		var ref struct {
			Rows []struct {
				Name    string
				Answers [][]int
				Off     []float64 `json:"disabled_score"`
				On      []float64 `json:"matched_score"`
				Wrong   []float64 `json:"wrong_score"`
			}
		}
		for _, meta := range src.Metadata {
			testcheck.NoError(t, json.Unmarshal([]byte(meta["record"]), &ref))
		}
		for k, arm := range []string{"disabled", "matched", "wrong"} {
			logits := testcheck.Must(safetensors.ReadF32(src.Tensors[arm+".logits"]))(t)
			supplied, native, shuffled := 0, 0, 0
			if len(ref.Rows) != 25 || len(logits) != 140*vocab {
				t.Fatal("changed continuation panel")
			}
			for _, row := range ref.Rows {
				n := len(row.Answers[0])
				got := testcheck.Must(inference.ScoreForcedChoices(logits[:n*vocab], vocab, row.Answers))(t)
				logits = logits[n*vocab:]
				want := [3][]float64{row.Off, row.On, row.Wrong}[k]
				if got.Tied || len(want) != 2 || len(got.Values) != 2 {
					t.Fatal("incomplete or tied choice", row.Name)
				}
				// Two summation orders for the full-vocabulary partition per token.
				for i, v := range want {
					if math.Abs(got.Values[i]-v) > float64(n*vocab)*roundoff.F64Epsilon {
						t.Fatal(name, arm, row.Name, i, got.Values[i], v)
					}
				}
				answer := 0
				if strings.HasSuffix(row.Name, "/relevant") {
					answer = 1
				}
				if got.Index == answer {
					switch {
					case strings.HasSuffix(row.Name, "/native"):
						native++
					case strings.HasSuffix(row.Name, "/shuffled"):
						shuffled++
					default:
						supplied++
					}
				}
			}
			if len(logits) != 0 || supplied != 15 || native != 3 || shuffled != [3]int{2, 3, 2}[k] {
				t.Fatal(name, arm, supplied, native, shuffled, len(logits))
			}
			t.Log(name, arm, "supplied", supplied, "unaided", native, "shuffled", shuffled)
		}
		testcheck.NoError(t, src.Close())
	}
}
