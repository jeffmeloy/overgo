package pilot

import (
	"fmt"
	"reflect"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestKeyCrossingSwapsOnlyTheNegativeBranch(t *testing.T) {
	t.Parallel()
	a, b := [][]byte{{1}, {2}, {3, 4}}, [][]byte{{5}, {6}, {7, 8}}
	both := testcheck.Must(crossRows(a, b))(t)
	if !reflect.DeepEqual(both, [2][][]byte{{{5}, {2}, {3, 4}}, {{1}, {6}, {7, 8}}}) || a[0][0] != 1 || b[0][0] != 5 {
		t.Fatal("changed a control or moved a positive row", both)
	}
	for _, bad := range [][][]byte{b[:2], {a[0], b[1], b[2]}, {b[0], a[1], a[2]}, {b[0], b[1], nil}} {
		if _, err := crossRows(a, bad); err == nil {
			t.Fatal("accepted an incomplete or duplicate branch")
		}
	}
}

func crossingFixture(t *testing.T) (TemplateResult, TemplateResult) {
	t.Helper()
	id := func(k artifact.Kind, label string) artifact.ID { return testutil.ArtifactID(t, k, label) }
	panel := func(names []string, build string) TemplateResult {
		var result TemplateResult
		result.Cap = time.Minute
		result.Search = id(artifact.KindEvidence, "search")
		result.Cost.Device = 30 * time.Second
		for _, name := range names {
			r := PilotReading{Arm: name, Device: time.Second}
			for i := range 10 {
				key := fmt.Sprint(i)
				row := PilotDraw{Case: id(artifact.KindEvidence, key), Request: id(artifact.KindFile, key), Run: id(artifact.KindRun, build+name+key), Image: id(artifact.KindOutput, name+key), Seed: uint64(i), Arm: name, pilotExpense: pilotExpense{Device: time.Second}}
				result.Draws.Draws = append(result.Draws.Draws, row)
				r.Cases = append(r.Cases, PilotVerdict{Case: row.Case, Family: key, Run: row.Run})
			}
			result.Judged.Arms = append(result.Judged.Arms, r)
		}
		return result
	}
	return panel(matchedOrder, "original"), panel([]string{"native", "matched-2b", "matched-4b", "published-format", "cached-native"}, "repeat")
}

func TestKeyCrossingRequiresExactReplayAndChargesPriorSpend(t *testing.T) {
	t.Parallel()
	source, current := crossingFixture(t)
	if left := testcheck.Must(crossingBudget(source, current))(t); left != source.Cap-source.Cost.Device {
		t.Fatal("changed original charge", left)
	}
	for name, mutate := range map[string]func(*TemplateResult){
		"pixels": func(r *TemplateResult) { r.Draws.Draws[14].Image = r.Draws.Draws[15].Image },
		"reuse":  func(r *TemplateResult) { r.Draws.Draws[10].Run = source.Draws.Draws[10].Run },
		"seed":   func(r *TemplateResult) { r.Draws.Draws[10].Seed++ },
		"judge": func(r *TemplateResult) {
			r.Judged.Judge.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "alternate")
		},
		"answer": func(r *TemplateResult) { r.Judged.Arms[2].Cases[7].Photo = true },
		"cost":   func(r *TemplateResult) { r.Cost.Failures++ },
		"panel":  func(r *TemplateResult) { r.Draws.Draws = r.Draws.Draws[:49] },
	} {
		_, bad := crossingFixture(t)
		mutate(&bad)
		if _, err := crossingBudget(source, bad); err == nil {
			t.Fatal("accepted changed", name)
		}
	}
	source.Cost.Device = 40 * time.Second
	if _, err := crossingBudget(source, current); err == nil {
		t.Fatal("started with no room for judgment")
	}
}

func TestKeyCrossingScoresAllFourConditionalChanges(t *testing.T) {
	t.Parallel()
	cases := []SliceCase{{Swaps: "b"}, {Swaps: "a"}}
	arm := func(name string, photo, spatial bool) PilotReading {
		r := PilotReading{Arm: name, Cases: []PilotVerdict{{Family: "pair", Photo: photo, Spatial: spatial}, {Family: "pair"}}}
		r.countAnswers()
		return r
	}
	c := keyCrossing{Controls: [2]PilotReading{arm("published-2b", true, false), arm("matched-2b", false, true)}}
	// In this example the empty branch controls photo and the positive
	// branch controls spatial. Reverse either edge and the signs change.
	x, y := arm(crossedKeys[0], false, false), arm(crossedKeys[1], true, true)
	got := testcheck.Must(c.compare(cases, []PilotReading{x, y}))(t)
	if len(got.Effects) != 4 || got.Questions != 4 || len(got.Correct) != 4 || got.Correct[x.Arm] != 0 || got.Correct[y.Arm] != 2 {
		t.Fatal(got)
	}
	for i, e := range got.Effects {
		if e.Spatial.Media != 1 || e.Photo.Media != 1 || i < 2 && (e.Photo.Losses != 1 || e.Spatial.Ties != 2) || i >= 2 && (e.Spatial.Wins != 1 || e.Photo.Ties != 2) {
			t.Fatal("wrong conditional comparison", i, e)
		}
	}
	y.Cases[0].Family = "different"
	if _, err := c.compare(cases, []PilotReading{x, y}); err == nil {
		t.Fatal("accepted a changed request family")
	}
}
