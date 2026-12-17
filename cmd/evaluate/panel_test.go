package main

import (
	"bytes"
	"encoding/base64"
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

// TestCurationDerivesFamiliesBeforeSampling gives two development records
// the same question direction. Their own hashes, the fit record and the
// audit record would all be searchable if the supplied view were trusted.
func TestCurationDerivesFamiliesBeforeSampling(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	source := testutil.ArtifactID(t, artifact.KindDataset, "families")
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "source", Artifacts: []artifact.Descriptor{{ID: source}}})
	testcheck.NoError(t, err)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	dir := t.TempDir()
	calls := map[string]string{}
	add := func(text, vector string) string {
		key := artifact.SHA256Hex([]byte(`{"model":"frozen","path":"/v1/embeddings","request":{"input":["` + text + `"]}}`))
		calls[key] = `{"data":[{"index":0,"embedding":` + vector + `}]}`
		return key
	}
	var raw bytes.Buffer
	var ids []string
	for i, label := range []string{"1", "2", "0", "8"} {
		var turns []artifact.RecordTurn
		var messages []map[string]string
		for j, prefix := range []string{"question ", "answer ", "more ", "next "} {
			role, text := []string{"user", "assistant"}[j%2], prefix+label
			messages = append(messages, map[string]string{"role": role, "content": text})
			turns = append(turns, artifact.RecordTurn{Role: role, Kind: "text", Text: text})
			add(text, []string{"[1,0]", "[1,0]", "[0,1]", "[-1,0]"}[i])
		}
		ids = append(ids, testcheck.Must(artifact.ConversationHash(turns))(t))
		testcheck.NoError(t, json.NewEncoder(&raw).Encode(map[string]any{"messages": messages}))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "input.jsonl"), raw.Bytes(), 0600))
	train := map[string]any{"path": "input.jsonl", "convention": "openai_messages", "use": "train", "terms": "local", "sha256": artifact.SHA256Hex(raw.Bytes())}
	cur := map[string]any{"fit_phrases": true, "sources": []any{train}, "responses": calls, "batch_size": 1, "query": "question 1", "k1": 1.2, "b": 0.75, "family_judge": "judge", "rewriter": "writer"}
	spec := map[string]any{"curation": cur, "graph": map[string]any{"max_levels": 5, "gain_epsilon": 1e-12, "min_size": 4, "min_weight": "0.1", "outlier_ratio": "2", "neighbours": 2, "subsamples": 2, "resolutions": []string{"1"}},
		"space": map[string]any{"model": "frozen", "processor": "pinned", "modality": "text", "dimensions": 2, "numerics": "unit f32"}, "design": "estimate", "half_width": 0.25, "z": 1.96}
	put := func(seed uint64, partition string, records ...dataset.Record) artifact.ID {
		t.Helper()
		view := testcheck.Must(dataset.NewMembership(source, seed, partition, records))(t)
		content := testcheck.Must(view.Content())(t)
		_, err := store.Commit(t.Context(), artifact.Batch{Key: view.ID.String(), Artifacts: []artifact.Descriptor{content.Descriptor}, Contents: []artifact.Content{content}})
		testcheck.NoError(t, err)
		return view.ID
	}
	publish := func(records ...dataset.Record) artifact.ID { return put(0, "development", records...) }
	fitRecord := dataset.Record{ID: ids[3], Group: ids[3]}
	fit := put(0, "fit", fitRecord)
	a, b := dataset.Record{ID: ids[0], Group: ids[0]}, dataset.Record{ID: ids[1], Group: ids[0]}
	good := publish(a, b)
	wrong := publish(a, dataset.Record{ID: ids[1], Group: ids[1]})
	short := publish(a)
	extra := publish(a, b, dataset.Record{ID: ids[2], Group: ids[2]})
	wrongFits := []artifact.ID{
		good, put(1, "fit", fitRecord), put(0, "fit"), put(0, "fit", fitRecord, a), put(0, "fit", dataset.Record{ID: ids[2], Group: ids[2]}),
		put(0, "fit", dataset.Record{ID: ids[3], Group: ids[2]}),
		testutil.ArtifactID(t, artifact.KindDatasetShard, "unknown"),
	}
	testcheck.NoError(t, store.Close())
	var binding, fitOut, generation string
	input, output := filepath.Join(dir, "request.json"), filepath.Join(dir, "selection.json")
	check := func(view artifact.ID, valid bool) {
		t.Helper()
		spec["membership"] = view
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = []string{"evaluate", "-build-panel", input, "-suite-out", output}
		if fitOut != "" {
			os.Args = append(os.Args, "-fit-out", fitOut)
		}
		err := run()
		if !valid {
			if err == nil {
				t.Fatal("admitted incorrect family or incomplete replay")
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("unexpected output: %v", err)
			}
			return
		}
		testcheck.NoError(t, err)
		var panel struct {
			Generation string `json:"fit_generation"`
			Items      []struct{ Family string }
			Retrieval  map[string]map[string]float64
			Families   *struct {
				Fit     artifact.ID `json:"fit_membership"`
				Phrases *struct {
					Feedback *struct {
						Turns, Pairs, Desirable, Undesirable, Groups int
						Evaluator                                    string
						Digests                                      map[string]string
					}
					Version       string
					Clusters      int
					Sets          map[string]struct{ Words int }
					SystemPrompts *struct {
						Eligible, Attempts, Accepted int
						Variant, Refusal             string
					} `json:"system_prompts"`
					RewriteUnits  int    `json:"rewrite_units"`
					RewriteDigest string `json:"rewrite_digest"`
					Rewrites      *struct {
						Attempts, Accepted, Exhausted int
						Settled                       bool
						Rounds                        []struct{ Added, Replayed int }
						Digest                        string
						CandidateDigest               string `json:"candidate_digest"`
						DecisionDigest                string `json:"decision_digest"`
						Calibration                   struct {
							MeaningRefused string `json:"meaning_refused"`
							FluencyRefused string `json:"fluency_refused"`
						}
					}
				}
				Candidates int
				Refusal    string
				Binding    string
			}
		}
		testcheck.NoError(t, jsonfile.Decode(output, &panel))
		report := testcheck.Must(os.ReadFile(output))(t)
		testcheck.NoError(t, os.Remove(output))
		generation = panel.Generation
		if (fitOut == "") != (generation == "") {
			t.Fatalf("unexpected fit generation %q", generation)
		}
		if len(panel.Items) != 1 || panel.Items[0].Family != a.Group || panel.Families == nil || panel.Families.Candidates < 1 || panel.Families.Refusal == "" || !artifact.ValidHexDigest(panel.Families.Binding) {
			t.Fatalf("expected one family with an explicit calibration fallback, got %+v", panel)
		}
		if panel.Families.Fit != fit {
			t.Fatalf("fit membership %s, want %s for record 8 alone", panel.Families.Fit, fit)
		}
		binding = panel.Families.Binding
		phrases := panel.Families.Phrases
		if phrases == nil || phrases.Clusters != 1 || !artifact.ValidHexDigest(phrases.Version) || phrases.Sets["reward"].Words != 4 || phrases.Sets["held-out"].Words != 4 {
			t.Fatalf("fit partition must contain only the two answers of record 8: %+v", phrases)
		}
		if cur["feedback"] != nil {
			f := phrases.Feedback
			if f == nil || f.Turns != 2 || f.Pairs != 0 || f.Desirable != 2 || f.Undesirable != 0 || f.Groups != 0 ||
				!artifact.ValidHexDigest(f.Evaluator) || f.Digests["unpaired"] == artifact.SHA256Hex(nil) || f.Digests["pairs"] != artifact.SHA256Hex(nil) || f.Digests["rollouts"] != artifact.SHA256Hex(nil) {
				t.Fatalf("only two originals from the verified fit are eligible: %+v", f)
			}
			if bytes.Contains(report, []byte("answer 8")) || bytes.Contains(report, []byte("next 8")) {
				t.Fatal("panel disclosed a completion")
			}
		} else if phrases.Feedback != nil {
			t.Fatal("implicit feedback")
		}
		if cur["system_prompt_variant"] != nil {
			got := phrases.SystemPrompts
			if got == nil || got.Eligible != 1 || got.Attempts != 1 || got.Accepted != 1 || got.Variant != "deslop" || got.Refusal == "" {
				t.Fatalf("expected one fit prompt and an explicit leakage fallback: %+v", got)
			}
		} else if phrases.SystemPrompts != nil {
			t.Fatal("unexpected system prompt replay")
		}
		if phrases.RewriteUnits != 0 || phrases.RewriteDigest != artifact.SHA256Hex(nil) {
			t.Fatalf("a fit without reward hits needs an explicit empty rewrite set: %+v", phrases)
		}
		if edits := phrases.Rewrites; edits == nil || edits.Attempts != 0 || edits.Accepted != 0 || edits.Exhausted != 0 || edits.Digest != artifact.SHA256Hex(nil) {
			t.Fatalf("expected an empty rewrite replay without model calls, got %+v", edits)
		}
		if audit := phrases.Rewrites; audit.CandidateDigest != artifact.SHA256Hex(nil) || audit.DecisionDigest != artifact.SHA256Hex(nil) {
			t.Fatalf("missing empty rewrite audit %+v", audit)
		}
		if r := phrases.Rewrites; !r.Settled || len(r.Rounds) != 1 || r.Rounds[0].Added != 0 || r.Rounds[0].Replayed != 0 {
			t.Fatalf("empty fit should stop on the first audit: %+v", r)
		}
		if c := phrases.Rewrites.Calibration; c.MeaningRefused != "no rewrite units to calibrate on" || c.FluencyRefused != c.MeaningRefused {
			t.Fatalf("missing empty fit calibration refusals %+v", c)
		}
		for _, mode := range []string{"meaning", "words"} {
			scores := panel.Retrieval[mode]
			if len(scores) != 2 || scores[a.ID] <= 0 || scores[b.ID] <= 0 {
				t.Fatalf("retrieval outside development: %v", scores)
			}
		}
	}
	check(good, true)
	discovered := binding
	for _, id := range wrongFits {
		cur["fit_membership"] = id
		check(good, false)
	}
	cur["fit_membership"] = fit
	check(good, true)
	if discovered != binding {
		t.Fatalf("confirming the same fit changed the derived evidence")
	}
	train["terms"] = "internal only"
	check(good, true)
	if discovered == binding {
		t.Fatal("source terms did not change the release binding")
	}
	train["terms"] = "local"
	cur["system_prompt_variant"] = "deslop"
	check(good, false)
	// Only label 8 is in the fit. A call on either development record
	// or on label 0 would have no matching request.
	const prompt = `Write a new system prompt for the conversation below: a short description, in the first person, of who answers as "My Response" and how they answer, so that it would guide those answers.
Keep the role, rules and context of the current system prompt. Do not mention a user, an assistant or an AI. Do not use these phrases: (none).
Reply with the new system prompt only.

Current system prompt: (none)
User Prompt: question 8
My Response: answer 8
User Prompt: more 8
My Response: next 8

New system prompt:
`
	const style = "I am a calm and careful writer. I answer in short, plain sentences and I keep my facts straight."
	const replyText = "I give short, precise answers and explain what I know in simple language."
	var added []string
	record := func(model, text, reply string, request map[string]any) {
		request["messages"] = []any{map[string]any{"role": "user", "content": text}}
		encoded := testcheck.Must(artifact.EncodeRecordJSON(map[string]any{"model": model, "path": "/v1/chat/completions", "request": request}))(t)
		key := artifact.SHA256Hex(encoded.Bytes())
		calls[key] = `{"choices":[{"message":{"content":"` + reply + `"}}]}`
		added = append(added, key)
	}
	record("writer", prompt, replyText, map[string]any{"temperature": json.Number("0.7"), "max_tokens": 400, "seed": artifact.HashUniform("system-seed", ids[3]+":0") % (1 << 31)})
	for _, text := range []string{style, style + " answer 8", replyText} {
		record("judge", "Prompt:\n"+text+"\n\nAnswer:\nanswer 8\nnext 8\n\nDoes the Prompt state any fact that appears in the Answer? Answer with exactly one word: yes or no.", "no", map[string]any{"temperature": 0, "max_tokens": 3})
	}
	check(good, true)
	if discovered == binding {
		t.Fatal("system threshold and prompt evidence omitted from binding")
	}
	policy := map[string]int{"low": 0, "high": 20, "meaning_penalty": 10}
	cur["feedback"] = policy
	check(good, false)
	cur["fluency_scorer"] = "scorer"
	check(good, true)
	prior := binding
	fitOut = dir
	check(good, false)
	fitOut = filepath.Join(dir, "fit")
	check(good, true)
	if !artifact.ValidHexDigest(generation) || binding != prior {
		t.Fatalf("generation %q changed selection", generation)
	}
	first := generation
	read := func(name string) []byte {
		t.Helper()
		return testcheck.Must(os.ReadFile(filepath.Join(fitOut, generation, name)))(t)
	}
	if artifact.SHA256Hex(read("manifest.json")) != first || !bytes.Contains(read("sft-records.jsonl"), []byte(ids[3])) ||
		bytes.Count(read("sft.jsonl"), []byte("\n")) != 1 || !bytes.Contains(read("sft.jsonl"), []byte("answer 8")) ||
		bytes.Count(read("unpaired.jsonl"), []byte("\n")) != 2 || len(read("pairs.jsonl"))+len(read("rollouts.jsonl")) != 0 {
		t.Fatal("unexpected fit records")
	}
	check(good, true)
	if generation != first {
		t.Fatal("lost report changed generation")
	}
	policy["meaning_penalty"] = 1
	check(good, true)
	if binding == prior || generation == first {
		t.Fatal("reward change did not invalidate feedback")
	}
	policy["high"] = 0
	check(good, false)
	policy["high"] = 20
	delete(cur, "fit_membership")
	check(good, false)
	cur["fit_membership"] = fit
	delete(cur, "feedback")
	check(good, false)
	fitOut = ""
	delete(cur, "fluency_scorer")
	cur["system_prompt_variant"] = "unknown"
	check(good, false)
	delete(cur, "system_prompt_variant")
	for _, key := range added {
		delete(calls, key)
	}
	cur["fit_phrases"] = false
	check(good, false)
	cur["fit_phrases"] = true
	delete(cur, "rewriter")
	cur["fluency_scorer"] = "scorer"
	check(good, false)
	delete(cur, "fluency_scorer")
	for _, view := range []artifact.ID{wrong, short, extra} {
		check(view, false)
	}
	delete(calls, add("more 0", "[0,1]"))
	check(good, false)
	add("more 0", "[0,1]")
	add("question 2", "[0,1]")
	add("more 2", "[0,1]")
	check(good, false)
}

// TestCurationBindsMediaBeforeSelection separates the two captions in text
// space. Their red PNGs have different dimensions and byte identities but
// the same aspect, colour and crop hashes. Both IDs would land in development.
func TestCurationBindsMediaBeforeSelection(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	source := testutil.ArtifactID(t, artifact.KindDataset, "captions")
	dir := t.TempDir()
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	flags, args := flag.CommandLine, os.Args
	t.Cleanup(func() { flag.CommandLine, os.Args = flags, args })
	var raw bytes.Buffer
	var records []dataset.Record
	calls := map[string]string{}
	images := map[string][]float32{}
	var blobs, keys []string
	for i, encoded := range []string{
		"iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR4nGP4z8AARwzEcQCukw/x0F8jngAAAABJRU5ErkJggg==",
		"iVBORw0KGgoAAAANSUhEUgAAAAUAAAAFCAIAAAACDbGyAAAAEUlEQVR4nGP4z8CAjBgo5AMA/XwY6E/Yk2MAAAAASUVORK5CYII=",
	} {
		caption := []string{"caption 1", "caption 6"}[i]
		testcheck.NoError(t, json.NewEncoder(&raw).Encode(map[string]string{"image": "data:image/png;base64," + encoded, "generated_caption": caption}))
		blob := artifact.SHA256Hex(testcheck.Must(base64.StdEncoding.DecodeString(encoded))(t))
		blobs = append(blobs, blob)
		images[blob] = []float32{1, 0}
		id := testcheck.Must(artifact.ConversationHash([]artifact.RecordTurn{{Role: "user", Kind: "image", Payload: testcheck.Must(artifact.EncodeRecordJSON(blob))(t)}, {Role: "assistant", Kind: "text", Text: caption}}))(t)
		records = append(records, dataset.Record{ID: id, Group: id})
		key := artifact.SHA256Hex([]byte(`{"model":"frozen","path":"/v1/embeddings","request":{"input":["` + caption + `"]}}`))
		keys = append(keys, key)
		calls[key] = `{"data":[{"index":0,"embedding":` + []string{"[1,0]", "[0,1]"}[i] + `}]}`
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "input.jsonl"), raw.Bytes(), 0600))
	apparent := testcheck.Must(dataset.NewMembership(source, 0, "development", slices.Clone(records)))(t)
	second := testcheck.Must(dataset.NewMembership(source, 0, "development", slices.Clone(records[1:])))(t)
	group := min(records[0].ID, records[1].ID)
	records[0].Group, records[1].Group = group, group
	joined := testcheck.Must(dataset.NewMembership(source, 0, "development", records))(t)
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "source", Artifacts: []artifact.Descriptor{{ID: source}}, Contents: []artifact.Content{testcheck.Must(joined.Content())(t), testcheck.Must(apparent.Content())(t), testcheck.Must(second.Content())(t)}})
	testcheck.NoError(t, err)
	testcheck.NoError(t, store.Close())
	shared := artifact.SHA256Hex([]byte(`{"dimension":2,"model":"frozen"}`))
	space := map[string]any{"model": "frozen", "processor": "image", "modality": "image", "dimensions": 2, "template": shared, "numerics": "unit f32"}
	media := map[string]any{"space": space, "vectors": images, "max_pixels": 25}
	src := map[string]any{"path": "input.jsonl", "convention": "image_caption", "use": "train", "terms": "local", "sha256": artifact.SHA256Hex(raw.Bytes())}
	cur := map[string]any{"sources": []any{src}, "responses": calls, "batch_size": 1, "family_judge": "judge", "images": media}
	spec := map[string]any{"curation": cur, "graph": map[string]any{"max_levels": 5, "gain_epsilon": 1e-12, "min_size": 4, "min_weight": "0.1", "outlier_ratio": "2", "neighbours": 2, "subsamples": 2, "resolutions": []string{"1"}},
		"space": map[string]any{"model": "frozen", "processor": "text", "modality": "text", "dimensions": 2, "numerics": "unit f32"}, "design": "estimate", "half_width": 0.25, "z": 1.96}
	input, output := filepath.Join(dir, "in.json"), filepath.Join(dir, "out.json")
	check := func(view artifact.ID, valid bool) {
		t.Helper()
		spec["membership"] = view
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		flag.CommandLine = flag.NewFlagSet("evaluate", flag.ContinueOnError)
		flag.CommandLine.SetOutput(io.Discard)
		os.Args = []string{"evaluate", "-build-panel", input, "-suite-out", output}
		err := run()
		if !valid {
			if err == nil {
				t.Fatal("admitted inconsistent media evidence")
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("unexpected output: %v", err)
			}
			return
		}
		testcheck.NoError(t, err)
		var result struct {
			Items    []struct{ Family string }
			Families struct {
				Media *struct {
					Images, Verified, Captions, Flagged, Moved int
					Refusal, Binding, Threshold                string
				}
			}
		}
		testcheck.NoError(t, jsonfile.Decode(output, &result))
		testcheck.NoError(t, os.Remove(output))
		m := result.Families.Media
		if view == second.ID {
			if len(result.Items) != 1 || result.Items[0].Family != records[1].ID || m == nil || m.Verified != 0 || m.Captions != 1 || m.Moved != 0 {
				t.Fatalf("unrelated training picture was excluded or held caption leaked: %+v, %+v", result, m)
			}
			return
		}
		if len(result.Items) != 1 || result.Items[0].Family != group || m == nil || m.Images != 2 || m.Verified != 1 || m.Captions != 2 || m.Flagged != 1 || m.Moved != 2 || m.Threshold != "0.2" || m.Refusal == "" || !artifact.ValidHexDigest(m.Binding) {
			t.Fatalf("wrong image membership or caption evidence %+v, %+v", result, m)
		}
	}
	check(joined.ID, true)
	check(apparent.ID, false)
	space["template"] = "other"
	check(joined.ID, false)
	space["template"] = shared
	media["max_pixels"] = 24
	check(joined.ID, false)
	media["max_pixels"] = 25
	delete(images, blobs[0])
	check(joined.ID, false)
	images[blobs[0]] = []float32{0, 0}
	check(joined.ID, false)
	images[blobs[0]] = []float32{1, 0}
	images[artifact.SHA256Hex([]byte("extra"))] = []float32{1, 0}
	check(joined.ID, false)
	delete(cur, "images")
	check(apparent.ID, false)
	cur["images"] = media
	delete(images, artifact.SHA256Hex([]byte("extra")))
	delete(cur, "family_judge")
	check(apparent.ID, false)
	cur["family_judge"] = "judge"
	// Only the first caption belongs to evaluation. A verified copy
	// must be excluded before requesting the other text embedding.
	held, _, _ := bytes.Cut(raw.Bytes(), []byte("\n"))
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "eval.jsonl"), held, 0600))
	cur["sources"] = []any{src, map[string]any{"path": "eval.jsonl", "convention": "image_caption", "use": "eval", "terms": "evaluation only", "sha256": artifact.SHA256Hex(held)}}
	delete(calls, keys[0])
	images[blobs[0]] = []float32{1, 0}
	check(second.ID, false)
	images[blobs[0]] = []float32{0, 1}
	check(second.ID, true)
}
