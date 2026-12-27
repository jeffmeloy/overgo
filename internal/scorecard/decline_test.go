package scorecard

import (
	"fmt"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestDeclineUsesMatchedReach separates the measured boundary from evidence
// implicating a change and from a repeated, isolated parent-child comparison.
func TestDeclineUsesMatchedReach(t *testing.T) {
	t.Parallel()
	const good, bad = "aaaaaaaaaaaa", "bbbbbbbbbbbb"
	key, command := strings.Repeat("c", 64), strings.Repeat("d", 64)
	model := testutil.ArtifactID(t, artifact.KindModel, "decline")
	sample := func(commit string, value float64, attempt int) Record {
		cell := Cell{Value: value, CodeCommit: commit, Newest: int64(attempt + 1), Unit: "tok/s", Driver: "one",
			Contract: Contract{Origin: originServing, Metric: warmRateMetric, Scope: testutil.ArtifactID(t, artifact.KindRecipe, "served")},
			Source:   testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprint(attempt)),
			Policy:   testutil.ArtifactID(t, artifact.KindProfile, "policy"), Environment: testutil.ArtifactID(t, artifact.KindEvidence, "machine")}
		return Record{Commit: commit, Cycle: commit, MachineIdentity: "machine", Commands: map[string]string{key: command},
			Rows: []Row{measuredFixture(model, map[metric.Name]Cell{metric.Throughput: cell})}}
	}
	var prior History
	for i, value := range []float64{100, 101, 100, 101, 100} {
		prior = prior.Then(sample(good, value, i))
	}
	explain := func(h History, hits []string, isolated bool) string {
		t.Helper()
		record, _ := h.Newest()
		row := record.Rows[0]
		answer := Answer{row, metric.Throughput, row.Cells[metric.Throughput]}
		return h.ExplainDecline(answer, key, command, func(from, to string) ([]string, bool, error) {
			if from != good || to != bad || hits == nil {
				t.Fatalf("unexpected reach comparison %s..%s", from, to)
			}
			return hits, isolated, nil
		})
	}
	loss := prior.Then(sample(bad, 75, 5))
	if got := explain(loss.Then(sample("later", 74, 6)), []string{"edit-one", "edit-two"}, false); !strings.Contains(got, "first measured bad "+bad) ||
		!strings.Contains(got, "allowed 8") || !strings.Contains(got, "implicated range edit-one edit-two, cause unknown") {
		t.Errorf("concurrent edits and a later bad reading: %s", got)
	}
	if got := explain(loss, []string{bad}, true); !strings.Contains(got, "implicated range "+bad+", cause unknown") {
		t.Errorf("the only edit is still only a candidate: %s", got)
	}
	replayed := loss.Then(sample(good, 100, 6)).Then(sample(bad, 75, 7))
	if got := explain(replayed, []string{bad}, true); !strings.Contains(got, "verified single cause "+bad) {
		t.Errorf("independent return to the parent and replay of the child: %s", got)
	}
	if got := explain(replayed, []string{bad}, false); !strings.Contains(got, "cause unknown") {
		t.Errorf("other changes in the replayed range: %s", got)
	}
	if got := explain(loss.Then(sample(good, 100, 4)).Then(sample(bad, 75, 5)), nil, true); !strings.HasPrefix(got, "cause unknown") {
		t.Errorf("republished attempts supplied a replay: %s", got)
	}
	other := sample(bad, 75, 5)
	other.Commands[key] = strings.Repeat("e", 64)
	if got := explain(prior.Then(other), nil, false); !strings.HasPrefix(got, "cause unknown") {
		t.Errorf("another command: %s", got)
	}
	for name, change := range map[string]func(*Cell){
		"inside variation":    func(c *Cell) { c.Value = 93 },
		"driver changed":      func(c *Cell) { c.Driver = "two" },
		"environment changed": func(c *Cell) { c.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "other") },
		"other request":       func(c *Cell) { c.Prompt = 8192 },
		"carried":             func(c *Cell) { c.Carried = true },
	} {
		record := sample(bad, 75, 5)
		cell := record.Rows[0].Cells[metric.Throughput]
		change(&cell)
		record.Rows[0].Cells[metric.Throughput] = cell
		if got := explain(prior.Then(record), nil, false); !strings.HasPrefix(got, "cause unknown") {
			t.Errorf("%s: %s", name, got)
		}
	}
}
