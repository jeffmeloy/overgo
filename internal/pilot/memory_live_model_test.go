//go:build modeltest

package pilot

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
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

// TestMemoryTransferSeparatesDonorRecallFromDatasetReadout checks the
// two independent entry conditions for the frozen 4B to 0.5B trial.
// The original case values are corpus fields. Edits are local controls.
func TestMemoryTransferSeparatesDonorRecallFromDatasetReadout(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	source := studyReading[curation.ContextPanel](t, "text/context-cases")
	profile := studyReading[memoryProfile](t, "text/memory-pair-43cac0dba175-profile")
	if source.ID != profile.Controls || source.Protocol != "case-number/v1" || source.TrainingExposure != "unknown" || len(source.Cases) != 5 || len(profile.Selected) != len(source.Cases) {
		t.Fatal("unknown provenance or control population")
	}
	gallery := testcheck.Must(ContextSuite(source, "retrieval"))(t).([]RetrievalPair)
	cost := profile.Gallery
	if cost.Elapsed <= 0 || cost.LanguagePeakBytes == 0 || cost.ProjectionPeakBytes == 0 || cost.Calls != 30 || cost.Reused != 0 {
		t.Fatal("uncosted retrieval", cost)
	}
	// A selected entry must identify its own family and supply the exact
	// number before it can be used as the lookup control.
	for i, c := range source.Cases {
		j := profile.Selected[i]
		if j < 0 || j >= len(gallery) || gallery[j].Family != c.Family || gallery[j].Query != c.Question || gallery[j].Text != c.Original.Context ||
			!slices.Contains(strings.Split(c.Original.Context, "\n"), "Case number: "+c.Original.Answer) ||
			c.Relevant.Answer == c.Original.Answer || c.Irrelevant.Answer != c.Original.Answer {
			t.Fatal("lookup did not recover the source", c.Family)
		}
	}
	// Hugging Face /api/models?author=OLAResearchX&full=true&limit=1000,
	// complete public response. This is a claim about this revision only.
	inventory := testcheck.Must(os.ReadFile(roots.References("xmemtransfer-4e530863", "ola-models-b8cd8ded.json")))(t)
	var releases []struct{ ID, SHA string }
	testcheck.NoError(t, json.Unmarshal(inventory, &releases))
	if artifact.SHA256Hex(inventory) != "b8cd8ded8f0e22afa5d9763bda7524079f94ec403080ce3f4fef143fb604b03a" || len(releases) != 39 {
		t.Fatal("refresh the release inventory")
	}
	qwen := map[string]string{}
	for _, r := range releases {
		if name, ok := strings.CutPrefix(r.ID, "OLAResearchX/xmemtransfer-"); ok && strings.HasPrefix(name, "qwen") {
			qwen[name] = r.SHA
		}
	}
	if len(qwen) != 5 ||
		qwen["qwen35-08b-source-50m"] != "acdbf44425dcf30a66927779d893286306c330d8" ||
		qwen["qwen35-q4b-from-qwen35-08b-20m"] != "3273bfd4fcc7804da994dda0e3624d97323ff8bf" ||
		qwen["qwen35-q9b-from-qwen35-08b-20m"] == "" ||
		qwen["qwen35-q2b-from-qwen35-08b-20m"] == "" ||
		qwen["qwen35-4b-from-pythia160m-20m"] == "" {
		t.Fatal("unreviewed transfer direction", qwen)
	}
	reader := openCalibrationReference(t, roots.References("xmemtransfer-4e530863", "reader.safetensors"), "04b345eb637137a8f5893b783618a2a5248f1fc68d2e853a3a737875285e6a1a")
	rawConfig := testcheck.Must(os.ReadFile(filepath.Join(roots.ResolveModelPath("Qwen2.5-0.5B"), "config.json")))(t)
	var config struct {
		Width uint64 `json:"hidden_size"`
	}
	testcheck.NoError(t, json.Unmarshal(rawConfig, &config))
	if artifact.SHA256Hex(rawConfig) != "ce7908dfd631cd1f713a65cbea3591d32acaab58d438127d70c5dfc5ce1fc1f0" || config.Width != 896 {
		t.Fatal("changed target geometry")
	}
	for _, name := range []string{"key", "value"} {
		shape := reader.Tensors[name].Shape
		if !slices.Equal(shape, []uint64{2560, 512}) || shape[0] == config.Width {
			t.Fatal("recheck target-side reader", shape)
		}
	}
	t.Logf("keep dataset lookup on %d families, gallery cost %s. Released reader outputs 2560 channels, target needs %d", len(source.Cases), cost.Elapsed, config.Width)
}
