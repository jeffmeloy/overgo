package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func questionRow(q []float32) any { return map[string]any{"question": q} }

func panelFixture(t *testing.T) (map[string]any, map[string]artifact.ID, func(int) []byte) {
	t.Helper()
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
	rows := map[string]any{"a": questionRow([]float32{1, 0}), "b": questionRow([]float32{1, 0}), "c": questionRow([]float32{0, 1})}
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
	return spec, views, build
}

// TestPanelEstimatesBindEverySelectedOutcome checks scored and unscored
// requests at the command boundary, including a changed outcome.
func TestPanelEstimatesBindEverySelectedOutcome(t *testing.T) {
	spec, _, build := panelFixture(t)
	type estimate struct {
		Mean      float64
		HalfWidth float64 `json:"half_width"`
	}
	type result struct {
		Input    artifact.ID
		Items    []struct{ Conversation string }
		Planned  *float64 `json:"planned_half_width"`
		Estimate *estimate
	}
	read := func() result {
		t.Helper()
		var got result
		testcheck.NoError(t, json.Unmarshal(build(2), &got))
		return got
	}
	base := read()
	if base.Planned == nil || *base.Planned != 0 || base.Estimate != nil {
		t.Fatalf("expected unscored census: %+v", base)
	}
	a, b := base.Items[0].Conversation, base.Items[1].Conversation
	values := map[string]any{a: 0, b: 1}
	spec["scores"] = map[string]any{"input": base.Input, "values": values}
	for _, score := range []int{0, 1} {
		values[a] = score
		got := read()
		if got.Input != base.Input || !slices.Equal(got.Items, base.Items) || got.Estimate == nil || got.Estimate.Mean != float64(1+score)/2 || got.Estimate.HalfWidth != 0 {
			t.Fatalf("scoring changed the census or used the wrong outcomes: %+v", got)
		}
	}
	delete(values, a)
	build(0)
	values["secret"] = 1
	build(0)
	delete(values, "secret")
	for _, bad := range []any{nil, -1, 0.5, 2} {
		values[a] = bad
		build(0)
	}
	values[a] = 1
	spec["seed"] = 4
	build(0)
	spec["design"] = "panel"
	delete(spec, "scores")
	screen := read()
	if screen.Planned != nil || screen.Estimate != nil {
		t.Fatalf("screening supplied a population interval: %+v", screen)
	}
	spec["scores"] = map[string]any{"input": screen.Input, "values": values}
	build(0)
}

// TestBuildPanelUsesOnlyTheBoundDevelopmentMembership exercises the command
// from a published split through the output file, with no model or oracle.
func TestBuildPanelUsesOnlyTheBoundDevelopmentMembership(t *testing.T) {
	spec, views, build := panelFixture(t)
	rows := spec["rows"].(map[string]any)
	graph := spec["graph"].(map[string]any)
	first := build(2)
	if !bytes.Equal(first, build(2)) {
		t.Fatal("replay changed")
	}
	rows["d"] = questionRow([]float32{-1, 0})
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
	rows["a"] = questionRow([]float32{1})
	build(0)
	rows["a"] = questionRow([]float32{0, 0})
	build(0)
	rows["a"] = map[string]any{"question": []float32{1, 0}, "representative": "secret"}
	build(0)
	spec["membership"] = views["audit"]
	spec["rows"] = map[string]any{"secret": questionRow([]float32{1, 0})}
	build(0)
}

// TestCurationBuildsPanelsFromSourceRows runs the same command on two
// populations. Only cleaned, admitted turns may ask for an embedding.
func TestCurationBuildsPanelsFromSourceRows(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	source := testutil.ArtifactID(t, artifact.KindDataset, "curation")
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "source", Artifacts: []artifact.Descriptor{{ID: source}}})
	testcheck.NoError(t, err)
	dir := t.TempDir()
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	input, output := filepath.Join(dir, "panel.json"), filepath.Join(dir, "out.json")
	write := func(name, text string) string {
		t.Helper()
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte(text), 0600))
		return artifact.SHA256Hex([]byte(text))
	}
	const first = `{"instruction":"Gold\u200b fish","output":"Yellow"}` + "\n"
	const second = `{"instruction":"Blue sea","output":"Water"}` + "\n"
	const held = `{"instruction":"A protected question","output":"Secret"}` + "\n"
	const overlap = `{"instruction":"A protected question","output":"A different answer"}` + "\n"
	training := first + held + overlap
	train := map[string]any{"path": "train.jsonl", "convention": "alpaca", "use": "train", "terms": "local", "sha256": write("train.jsonl", training)}
	eval := map[string]any{"path": "held.jsonl", "convention": "alpaca", "use": "eval", "terms": "local", "sha256": write("held.jsonl", held)}
	calls := map[string]string{}
	add := func(text, vector string) string {
		key := artifact.SHA256Hex([]byte(`{"model":"frozen","path":"/v1/embeddings","request":{"input":["` + text + `"]}}`))
		calls[key] = `{"data":[{"index":0,"embedding":` + vector + `}]}`
		return key
	}
	add("Gold fish", "[2,0]")
	answer := add("Yellow", "[1,0]")
	query := add("fish", "[1,0]")
	cur := map[string]any{"sources": []any{train, eval}, "responses": calls, "batch_size": 1, "query": "fish", "k1": 1.2, "b": 0.75}
	spec := map[string]any{"curation": cur, "graph": map[string]any{"max_levels": 5, "gain_epsilon": 1e-12, "min_size": 4, "min_weight": "0.1", "outlier_ratio": "2", "neighbours": 2, "subsamples": 2, "resolutions": []string{"1"}},
		"space": map[string]any{"model": "frozen", "processor": "pinned", "modality": "text", "dimensions": 2, "numerics": "unit f32"}, "design": "estimate", "half_width": 0.25, "z": 1.96}
	var records []dataset.Record
	var views []artifact.ID
	for i, pair := range [][2]string{{"Gold\u200b fish", "Yellow"}, {"Blue sea", "Water"}} {
		id := testcheck.Must(artifact.ConversationHash([]artifact.RecordTurn{{Role: "user", Kind: "text", Text: pair[0]}, {Role: "assistant", Kind: "text", Text: pair[1]}}))(t)
		records = append(records, dataset.Record{ID: id, Group: id})
		split := testcheck.Must(dataset.SplitOf(source, uint64(i), []dataset.PartitionRecords{{Name: "audit", Records: []dataset.Record{{ID: "sealed", Group: "sealed"}}}, {Name: "development", Records: records}}))(t)
		batch := testcheck.Must(split.PublicationBatch(split.Split.ID.String(), nil))(t)
		_, err = store.Commit(t.Context(), batch)
		testcheck.NoError(t, err)
		views = append(views, split.Memberships[1].ID)
	}
	testcheck.NoError(t, store.Close())
	spec["membership"] = views[0]
	build := func(n int) []byte {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = []string{"evaluate", "-build-panel", input, "-suite-out", output}
		err := run()
		if n == 0 {
			if err == nil {
				t.Fatal("accepted unbound input")
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("unexpected output: %v", err)
			}
			return nil
		}
		testcheck.NoError(t, err)
		var result struct {
			Items     []struct{ Conversation string }
			Retrieval map[string]map[string]float64
		}
		testcheck.NoError(t, jsonfile.Decode(output, &result))
		words, meaning := result.Retrieval["words"], result.Retrieval["meaning"]
		if len(result.Items) != n || len(words) != 1 || len(meaning) != n || words[records[0].ID] <= 0 || meaning[records[0].ID] != 1 {
			t.Fatalf("bad development result %+v", result)
		}
		data := testcheck.Must(os.ReadFile(output))(t)
		testcheck.NoError(t, os.Remove(output))
		return data
	}
	baseline := build(1)
	if !bytes.Equal(baseline, build(1)) {
		t.Fatal("nondeterministic replay")
	}
	delete(calls, answer)
	build(0)
	add("Yellow", "[0,0]")
	build(0)
	add("Yellow", "[1,0]")
	calls[query] = `{"data":[{"index":1,"embedding":[1,0]}]}`
	build(0)
	add("fish", "[1,0]")
	foreign := add("Secret", "[1,0]")
	build(0)
	delete(calls, foreign)
	calls[query] = `{"data":[{"embedding":[1,0]}]}`
	build(0)
	add("fish", "[1,0]")
	spec["rows"] = map[string]any{}
	build(0)
	delete(spec, "rows")
	eval["sha256"] = write("held.jsonl", held+"{oops}\n")
	build(0)
	eval["sha256"] = write("held.jsonl", held)
	write("train.jsonl", training+"\n")
	build(0)
	write("train.jsonl", training)
	train["use"] = "eval"
	build(0)
	train["use"] = "train"
	digest := write("train.jsonl", training+second)
	build(0)
	train["sha256"] = digest
	add("Blue sea", "[0,1]")
	add("Water", "[0,1]")
	build(0)
	spec["membership"] = views[1]
	build(2)
	train["path"] = "../train.jsonl"
	build(0)
}
