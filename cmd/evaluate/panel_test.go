package main

import (
	"bytes"
	"flag"
	"io"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestBuildPanelUsesOnlyTheBoundDevelopmentMembership exercises the command
// from a published split through the output file, with no model or oracle.
func TestBuildPanelUsesOnlyTheBoundDevelopmentMembership(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	source := testutil.ArtifactID(t, artifact.KindDataset, "panel")
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "source", Artifacts: []artifact.Descriptor{{ID: source}}})
	testcheck.NoError(t, err)
	parts := []dataset.PartitionRecords{
		{Name: "development", Records: []dataset.Record{{ID: "a", Group: "first"}, {ID: "b", Group: "first"}, {ID: "c", Group: "second"}}},
		{Name: "audit", Records: []dataset.Record{{ID: "secret", Group: "other"}}},
	}
	views := map[string]artifact.ID{}
	for seed := range 2 {
		split := testcheck.Must(dataset.SplitOf(source, uint64(seed), parts))(t)
		batch := testcheck.Must(split.PublicationBatch(split.Split.ID.String(), nil))(t)
		_, err = store.Commit(t.Context(), batch)
		testcheck.NoError(t, err)
		for _, m := range split.Memberships {
			views[m.Partition] = m.ID
		}
		if seed == 0 {
			parts[0].Records = append(parts[0].Records, dataset.Record{ID: "d", Group: "third"})
			views["small"] = views["development"]
		}
	}
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	input, output := filepath.Join(roots.Datasets, "panel.json"), filepath.Join(t.TempDir(), "result.json")
	row := func(q []float32) any { return map[string]any{"question": q} }
	rows := map[string]any{"a": row([]float32{1, 0}), "b": row([]float32{1, 0}), "c": row([]float32{0, 1})}
	graph := map[string]any{"max_levels": 5, "gain_epsilon": 1e-12, "min_size": 4, "min_weight": "0.1", "outlier_ratio": "2", "neighbours": 2, "subsamples": 2, "resolutions": []string{"1"}}
	spec := map[string]any{"membership": views["small"], "rows": rows, "graph": graph, "design": "estimate", "half_width": 0.25, "z": 1.96, "seed": 3,
		"space": map[string]any{"model": "frozen", "processor": "pinned", "modality": "text", "dimensions": 2, "numerics": "unit f32"}}
	build := func(want int) []byte {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = []string{"evaluate", "-build-panel", input, "-suite-out", output}
		err := run()
		if want == 0 {
			if err == nil {
				t.Fatal("invalid panel admitted")
			}
			if _, statErr := os.Stat(output); !os.IsNotExist(statErr) {
				t.Fatalf("bad panel wrote an output: %v", statErr)
			}
			return nil
		}
		testcheck.NoError(t, err)
		var result struct {
			Membership artifact.ID
			Items      []struct{ Area, Conversation, Family string }
			Stability  *float64
		}
		testcheck.NoError(t, jsonfile.Decode(output, &result))
		if result.Membership != spec["membership"] || len(result.Items) != want || result.Stability != nil {
			t.Fatalf("unexpected panel %+v", result)
		}
		// The fourth record brings the connected graph to min_size.
		expectedArea := "unclustered"
		if want == 3 {
			expectedArea = "area-00"
		}
		seen := map[string]bool{}
		for _, item := range result.Items {
			if item.Area != expectedArea || seen[item.Family] || rows[item.Conversation] == nil {
				t.Fatalf("invalid pick %+v", item)
			}
			seen[item.Family] = true
		}
		data := testcheck.Must(os.ReadFile(output))(t)
		testcheck.NoError(t, os.Remove(output))
		return data
	}
	first := build(2)
	if !bytes.Equal(first, build(2)) {
		t.Fatal("replay changed")
	}
	rows["d"] = row([]float32{-1, 0})
	build(0)
	spec["membership"] = views["development"]
	build(3)
	spec["design"] = "panel"
	build(3)
	graph["neighbours"] = 0
	build(0)
	graph["neighbours"] = 2
	graph["resolutions"] = []string{"NaN"}
	build(0)
	graph["resolutions"] = []string{"1"}
	spec["membership"] = testutil.ArtifactID(t, artifact.KindDatasetShard, "absent")
	build(0)
	spec["membership"] = views["development"]
	delete(rows, "a")
	build(0)
	rows["a"] = row([]float32{1})
	build(0)
	rows["a"] = row([]float32{0, 0})
	build(0)
	rows["a"] = map[string]any{"question": []float32{1, 0}, "representative": "secret"}
	build(0)
	spec["membership"] = views["audit"]
	spec["rows"] = map[string]any{"secret": row([]float32{1, 0})}
	build(0)
}
