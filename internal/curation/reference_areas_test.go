package curation

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

func replayAreaRows(t *testing.T, cfg AreaSettings, run *nearRun, related []entryRow) ([]string, float64, float64, int) {
	t.Helper()
	vectors := run.conversationVectors()
	reps := map[string]string{}
	for _, id := range vectors.ids {
		reps[id] = id
	}
	for _, e := range related {
		if e.Table != "related_group" {
			continue
		}
		var r struct {
			ID             string `json:"conv_id"`
			Representative string
		}
		testcheck.NoError(t, json.Unmarshal(e.Row, &r))
		// A membership can use a subset of the recorded conversation table.
		// Never add representatives from outside that view to the neighbour graph.
		if _, admitted := reps[r.ID]; admitted {
			reps[r.ID] = r.Representative
		}
	}
	names, gamma, stability, outliers, err := vectors.areas(reps, run.identity.dimension, cfg)
	testcheck.NoError(t, err)
	var got []string
	for _, id := range vectors.ids {
		got = append(got, string(canonicalJSON(map[string]string{"area": names[reps[id]], "conv_id": id, "source": "graph"})))
	}
	slices.Sort(got)
	t.Logf("%d conversations, %d representatives, %d outliers, resolution %g, stability %g", len(got), len(names), outliers, gamma, stability)
	return got, gamma, stability, outliers
}

func TestReleasedAreasMatchPinnedFamilies(t *testing.T) {
	data := testcheck.Must(os.ReadFile("testdata/combine_sharegpt_area_settings.json"))(t)
	var cfg struct {
		AreaSettings
		Commit                string
		Stability, Resolution float64
		Outliers              int
	}
	testcheck.NoError(t, json.Unmarshal(data, &cfg))
	if cfg.Commit != loadReferencePin(t).Commit || artifact.SHA256Hex(data) != "7e9c3af9e8cfe98327c6cb9d370edfc4a62ab75d825dd0ea35d8057feefd8194" {
		t.Fatal("area recording differs from the pinned reference")
	}
	run, expected := stageNearRun(t)
	rows := pinnedStageEntry(t, "testdata/combine_sharegpt_areas.jsonl.gz", "010-areas.jsonl.gz")
	want := tableRows(t, rows, "area")
	got, gamma, stability, outliers := replayAreaRows(t, cfg.AreaSettings, run, expected.related)
	// Also compare the measurements of the original stage run, absent from the entry's table.
	if gamma != cfg.Resolution || stability != cfg.Stability || outliers != cfg.Outliers {
		t.Errorf("stage 010 chose %g at %g with %d outliers", gamma, stability, outliers)
	}
	if !slices.Equal(got, want) {
		for i := range min(len(got), len(want)) {
			if got[i] != want[i] {
				t.Errorf("row %d: got %s, want %s", i, got[i], want[i])
				break
			}
		}
		t.Errorf("stage 010 differs across %d rows, expected %d", len(got), len(want))
	}
	// Replay a restricted view with the original group table. Its geometry must
	// be identical to the one obtained after removing every excluded group.
	families, withheld := relatedFamilies(t, expected.related)
	var admitted []entryRow
	for _, row := range expected.related {
		if row.Table != "related_group" {
			continue
		}
		var record struct {
			ID string `json:"conv_id"`
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &record))
		if withheld[record.ID] || testcheck.Must(dataset.FamilyView(families[record.ID]))(t) != dataset.SliceViewFit {
			delete(run.conversations, record.ID)
		} else {
			admitted = append(admitted, row)
		}
	}
	if len(admitted) == 0 || len(admitted) >= len(want) {
		t.Fatal("the fixture must include both fit and excluded families")
	}
	fit, _, _, _ := replayAreaRows(t, cfg.AreaSettings, run, admitted)
	mixed, _, _, _ := replayAreaRows(t, cfg.AreaSettings, run, expected.related)
	if len(fit) != len(admitted) || !slices.Equal(fit, mixed) {
		t.Fatal("excluded groups changed the fitted areas")
	}
	run, expected = m2NearRun(t)
	got, _, _, _ = replayAreaRows(t, cfg.AreaSettings, run, expected.related)
	requirePinnedTable(t, "area", got)
}
