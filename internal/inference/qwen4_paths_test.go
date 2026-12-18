package inference

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"io"
	"math"
	"os"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func readQwen4Reference(t *testing.T, path, digest string, out any) {
	t.Helper()
	data := testcheck.Must(os.ReadFile(path))(t)
	if artifact.SHA256Hex(data) != digest {
		t.Fatal("changed Qwen4 reference", path)
	}
	reader := testcheck.Must(gzip.NewReader(bytes.NewReader(data)))(t)
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(io.ReadAll(reader))(t), out))
	testcheck.NoError(t, reader.Close())
}

const (
	qwen4ParentDigest = "23bb6cb5c79dcbf4b3c1cd46d34e2175706b139f96341d4f3b14928d8434466e"
	qwen4RowsDigest   = "8fe4a3d0bd589dcf9ceb7c8fa24ada00b9ddec139cb0e35714e0fb621c5918ef"
)

type qwen4History struct{ Prompt, Tokens, Parent []tokenizer.TokenID }
type qwen4Prediction struct {
	IDs, Floor []tokenizer.TokenID
	Margins    []float64
}

// qwen4ReferencePaths joins two independent eager FP32 Transformers runs by
// the digest of the complete input panel. IDs and Margins are the untouched
// Q8 checkpoint replay. Floor repeats it with only the DeltaNet query and key
// normalization changed from sqrt(sum + eps) to max(sqrt(sum), eps), as in
// GGML. Each position, including the stop,
// sees the same prompt and incumbent tokens up to but excluding that position.
// After a fork, agreement measures conditional picks only.
func qwen4ReferencePaths(t *testing.T) ([]qwen4History, []qwen4Prediction) {
	t.Helper()
	var bf16 struct{ Cases []qwen4History }
	readQwen4Reference(t, "testdata/qwen4_parent_paths.json.gz", qwen4ParentDigest, &bf16)
	var q8 struct {
		Histories, Rows string
		Cases           []qwen4Prediction
	}
	readQwen4Reference(t, "testdata/qwen4_q8_paths.json.gz", "1bb1678df5d87aca733680da738b5bf90c873c2812eacc38078868c8d2c6d4e4", &q8)
	if q8.Histories != qwen4ParentDigest || q8.Rows != qwen4RowsDigest || len(bf16.Cases) != 40 || len(q8.Cases) != len(bf16.Cases) {
		t.Fatal("Qwen4 paths differ in inputs, model or request count")
	}
	for i, c := range bf16.Cases {
		p := q8.Cases[i]
		n := len(c.Tokens)
		if len(c.Prompt) == 0 || n == 0 || len(c.Parent) != n || len(p.IDs) != n || len(p.Floor) != n || len(p.Margins) != n {
			t.Fatalf("case %d has incomplete reference paths", i)
		}
		for j, lead := range p.Margins {
			if !(lead > 0) || math.IsInf(lead, 0) || p.IDs[j] < 0 || p.IDs[j] >= 248320 || p.Floor[j] < 0 || p.Floor[j] >= 248320 {
				t.Fatalf("case %d position %d: invalid Q8 winners %d/%d or lead %g", i, j, p.IDs[j], p.Floor[j], lead)
			}
		}
	}
	return bf16.Cases, q8.Cases
}

// TestQwen4ReferencePaths separates the effect of the weight conversion from the serving arithmetic.
func TestQwen4ReferencePaths(t *testing.T) {
	histories, q8 := qwen4ReferencePaths(t)
	var total, parent, quantized, shared, complete, shifted int
	var lost []int
	for i, c := range histories {
		if slices.Equal(c.Tokens, c.Parent) {
			complete++
			if !slices.Equal(q8[i].IDs, c.Parent) {
				lost = append(lost, i)
			}
		}
		for j, want := range c.Parent {
			total++
			if q8[i].IDs[j] != q8[i].Floor[j] {
				shifted++
				t.Logf("case %d position %d: original %d (lead %g), norm floor %d", i, j, q8[i].IDs[j], q8[i].Margins[j], q8[i].Floor[j])
			}
			if c.Tokens[j] == want {
				parent++
			}
			if q8[i].IDs[j] == want {
				quantized++
			}
			if q8[i].IDs[j] == c.Tokens[j] {
				shared++
			}
		}
	}
	if shifted != 1 {
		t.Errorf("changing only DeltaNet normalization changed %d decisions, want 1", shifted)
	}
	if total != 653 || parent != 629 || quantized != 631 || shared != 619 || complete != 31 || !slices.Equal(lost, []int{4, 8, 17, 31}) {
		t.Fatalf("%d positions, incumbent and Q8 matched parent %d and %d, matched each other %d, %d complete parent matches, Q8 lost %v", total, parent, quantized, shared, complete, lost)
	}
}
