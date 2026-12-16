package composition

import (
	"fmt"
	"maps"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestBridgeSelectionUsesPairedNativeDevelopmentEvidence contrasts a stable
// family effect with equally large but reversed seed effects. The latter look
// perfect to a per-example maximum and fail both cross-fit directions.
func TestBridgeSelectionUsesPairedNativeDevelopmentEvidence(t *testing.T) {
	t.Parallel()
	names := []string{"native", "donor-control", "shuffled-match", "scaled-procrustes", "ridge", "robust", "ridge/next-layer", "ridge/other-token"}
	arms := make([]bridgeArm, len(names))
	for i, name := range names {
		arms[i] = bridgeArm{Model: testutil.ArtifactID(t, artifact.KindModel, name), Receipt: testutil.ArtifactID(t, artifact.KindEvidence, name),
			ControlOnly: i == 1 || i == 2, Draws: map[bridgeCase]bridgeDraw{}}
	}
	halves := map[uint64]int{11: 0, 29: 1}
	development := map[artifact.ID]string{}
	var cases []bridgeCase
	var families []string
	for i := 0; len(families) < 12; i++ {
		family := artifact.SHA256Hex(fmt.Appendf(nil, "prompt %d", i))
		if testcheck.Must(dataset.FamilyView(family))(t) != string(DevelopmentView.View()) {
			continue
		}
		n := len(families)
		families = append(families, family)
		for seed := range halves {
			c := bridgeCase{Family: family, Request: testutil.ArtifactID(t, artifact.KindEvidence, "request "+family), Seed: seed}
			development[c.Request] = family
			cases = append(cases, c)
			for j, arm := range arms {
				// Only ridge and robust alternate real gains. The donor,
				// shuffle, and changed layer and alignment are controls.
				draw := bridgeDraw{First: time.Second, Peak: 100, Right: j == 1 || j == 2 || j == 4+n%2}
				arm.Draws[c] = draw
			}
		}
	}
	selection := testcheck.Must(crossFitBridges(development, halves, arms))(t)
	for held, choices := range selection.Choices {
		for i, family := range selection.Families {
			if choices.Local[i] != arms[4+slices.Index(families, family)%2].Model || (choices.Pooled != arms[4].Model && choices.Pooled != arms[5].Model) {
				t.Fatalf("wrong choices for held half %d, family %s: %+v", held, family, choices)
			}
		}
	}
	reordered := slices.Clone(arms)
	slices.Reverse(reordered[1:])
	other := testcheck.Must(crossFitBridges(development, halves, reordered))(t)
	if selection.Pooled != other.Pooled || !slices.Equal(selection.AgainstPooled, other.AgainstPooled) {
		t.Fatal("the pooled tie changed when candidate receipts arrived in reverse order")
	}
	reordered[1].Receipt = arms[0].Receipt
	if _, err := crossFitBridges(development, halves, reordered); err == nil {
		t.Fatal("two models shared a receipt")
	}
	if _, err := crossFitBridges(nil, halves, arms); err == nil {
		t.Fatal("an empty panel produced a selection")
	}
	if selection.Selected.Right != len(cases) || selection.Pooled.Right != len(cases)/2 ||
		selection.Selected.First != time.Duration(len(cases))*time.Second || selection.Selected.Peak != 100 ||
		selection.PooledTail != 1.0/64 || selection.NativeTail != 1.0/4096 {
		t.Fatalf("family effect did not survive the seed swap: %+v", selection)
	}
	for i := 6; i < len(arms); i++ {
		if selection.Arms[arms[i].Model].Right != 0 || selection.Arms[arms[4].Model].Right == 0 {
			t.Fatal("changed layer or token alignment pooled into ridge")
		}
	}
	for _, c := range cases {
		if halves[c.Seed] == 1 {
			arms[4].Draws[c], arms[5].Draws[c] = arms[5].Draws[c], arms[4].Draws[c]
		}
	}
	noise := testcheck.Must(crossFitBridges(development, halves, arms))(t)
	if noise.Selected.Right != 0 || noise.PooledTail != 1 {
		t.Fatalf("seed noise qualified: %+v", noise)
	}
	for _, c := range cases {
		arms[4].Draws[c] = bridgeDraw{First: time.Second, Peak: 101, Right: true}
		arms[5].Draws[c] = bridgeDraw{First: time.Second, Peak: 100, Right: true, Fallback: true}
	}
	if got := testcheck.Must(crossFitBridges(development, halves, arms))(t); got.Selected.Right != 0 {
		t.Fatalf("fallback or peak hidden: %+v", got)
	}
	for _, view := range SliceViews() {
		if view == DevelopmentView.View() {
			continue
		}
		bad := slices.Clone(cases)
		for i := 0; ; i++ {
			bad[0].Family = artifact.SHA256Hex(fmt.Appendf(nil, "sealed %d", i))
			if testcheck.Must(dataset.FamilyView(bad[0].Family))(t) == string(view) {
				break
			}
		}
		for _, arm := range arms {
			arm.Draws[bad[0]] = arm.Draws[cases[0]]
			delete(arm.Draws, cases[0])
		}
		if _, err := crossFitBridges(development, halves, arms); err == nil {
			t.Errorf("selection read %s", view)
		}
		for _, arm := range arms {
			arm.Draws[cases[0]] = arm.Draws[bad[0]]
			delete(arm.Draws, bad[0])
		}
	}
	delete(arms[3].Draws, cases[0])
	if _, err := crossFitBridges(development, halves, arms); err == nil {
		t.Fatal("unmatched candidate accepted")
	}
}

func TestProblemProgressionReplaysAdvancementRetentionAndStops(t *testing.T) {
	t.Parallel()
	model := func(name string) artifact.ID { return testutil.ArtifactID(t, artifact.KindModel, name) }
	p := progression{Cap: 5 * time.Second, Targets: []int{3, 2}, Pool: []artifact.ID{model("ridge"), model("robust"), model("scaled-procrustes")}}
	var order []artifact.ID
	outcomes := map[artifact.ID]studyAttempt{}
	next := func() studyTurn { return testcheck.Must(p.replay(order, outcomes))(t) }
	record := func(level, arm int, correct []int, failure string) {
		id := testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprint("attempt ", len(order)))
		order = append(order, id)
		attempt := studyAttempt{ID: id, Model: p.Pool[arm], Level: &level, View: DevelopmentView.View(), GPU: time.Second, Correct: correct, Failure: failure}
		if failure == "" {
			attempt.Protected, attempt.Swaps, attempt.Rare = []int64{0}, []int64{0}, []int64{0}
		}
		outcomes[id] = attempt
	}
	record(0, 0, nil, "capture failed")
	if got := next(); got.Level != 0 || got.Model != p.Pool[1] || got.Spent != time.Second {
		t.Fatalf("lost failure %+v", got)
	}
	record(0, 1, []int{3}, "")
	if got := next(); got.Level != 1 || got.Model != p.Pool[0] {
		t.Fatalf("first target %+v", got)
	}
	record(1, 0, []int{2, 2}, "")
	if got := next(); got.Level != 1 || got.Model != p.Pool[1] {
		t.Fatalf("prior level lost %+v", got)
	}
	record(1, 1, []int{3, 2}, "")
	last := order[3]
	pass := outcomes[last]
	if got := next(); got.Stop != "target" {
		t.Fatalf("missed target %+v", got)
	}
	for _, group := range []string{"protected", "swaps", "rare"} {
		loss := pass
		lost := []int64{1}
		switch group {
		case "protected":
			loss.Protected = lost
		case "swaps":
			loss.Swaps = lost
		case "rare":
			loss.Rare = lost
		}
		outcomes[last] = loss
		if got := next(); got.Level != 1 || got.Model != p.Pool[2] {
			t.Errorf("ignored %s loss: %+v", group, got)
		}
	}
	record(1, 2, nil, "fit failed")
	if got := next(); got.Stop != "cap" || got.Spent != p.Cap {
		t.Fatalf("budget %+v", got)
	}
	p.Cap += time.Second
	if got := next(); got.Stop != "exhausted" {
		t.Fatalf("exhaustion %+v", got)
	}
	for _, i := range []int{0, len(order) - 1} {
		missing := maps.Clone(outcomes)
		delete(missing, order[i])
		if _, err := p.replay(order, missing); err == nil {
			t.Fatalf("lost failure %d", i)
		}
	}
	for _, view := range []SearchView{ComparisonView, FitView, {}} {
		sealed := pass
		sealed.View = view.View()
		outcomes[last] = sealed
		if _, err := p.replay(order, outcomes); err == nil {
			t.Errorf("progressed from %q", view.View())
		}
	}
}
