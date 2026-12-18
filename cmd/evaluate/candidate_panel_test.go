package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestCandidatePanelRejectsLeakageBeforeModelCalls checks the command on a private mixed corpus.
func TestCandidatePanelRejectsLeakageBeforeModelCalls(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root := roots.Datasets
	input, output := filepath.Join(root, "request.json"), filepath.Join(root, "sealed.json")
	var train bytes.Buffer
	for i := range 64 {
		fmt.Fprintf(&train, `{"messages":[{"role":"user","content":"private question %d"},{"role":"assistant","content":"private answer %d"}]}`+"\n", i, i)
		fmt.Fprintf(&train, `{"messages":[{"role":"system","content":"Use words."},{"role":"user","content":"private question %d"},{"role":"assistant","content":"private answer %d"}]}`+"\n", i, i)
	}
	held := `{"messages":[{"role":"user","content":"private question 2"},{"role":"assistant","content":"held out answer"}]}` + "\n"
	reference := "private question 3\n"
	source := func(name, data, use string) map[string]any {
		testcheck.WriteTextFile(t, root, name, data)
		return map[string]any{"path": name, "convention": "openai_messages", "sha256": artifact.SHA256Hex([]byte(data)), "terms": "local test", "use": use}
	}
	sources := []map[string]any{source("train.jsonl", train.String(), "train"), source("eval.jsonl", held, "eval")}
	testcheck.WriteTextFile(t, root, "held.txt", reference)
	refs := map[string]string{"held.txt": artifact.SHA256Hex([]byte(reference))}
	spec := map[string]any{"sources": sources, "eval_references": refs}
	run := func(valid bool) []byte {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		err := runEvaluationCommand("-seal-panel", input, "-suite-out", output)
		if !valid {
			if err == nil {
				t.Fatal("invalid candidate admitted")
			}
			if _, e := os.Stat(output); !os.IsNotExist(e) {
				t.Fatalf("wrote report on refusal: %v", e)
			}
			return nil
		}
		testcheck.NoError(t, err)
		data := testcheck.Must(os.ReadFile(output))(t)
		testcheck.NoError(t, os.Remove(output))
		return data
	}
	first := run(true)
	var report struct {
		Split    artifact.ID
		Contexts int
		Views    map[string]struct {
			Records    int
			Families   int
			Membership artifact.ID
		}
	}
	testcheck.NoError(t, json.Unmarshal(first, &report))
	if report.Split.Kind() != artifact.KindDataset || len(report.Views) != 5 || report.Contexts != report.Views["fit"].Records+report.Views["development"].Records || report.Views["eval"].Records != 3 || report.Views["eval"].Families != 2 || bytes.Contains(first, []byte("private")) || bytes.Contains(first, []byte("held out")) {
		t.Fatalf("unsealed or incomplete report %s", first)
	}
	total := 0
	for _, view := range report.Views {
		if view.Membership.Kind() != artifact.KindDatasetShard || view.Records == 0 {
			t.Fatalf("invalid view %+v", view)
		}
		total += view.Records
	}
	if total != 65 {
		t.Fatalf("got %d records including duplicated context", total)
	}
	slices.Reverse(sources)
	if !bytes.Equal(first, run(true)) {
		t.Fatal("input order changed the release")
	}
	sources[1]["terms"] = "other local test"
	if bytes.Equal(first, run(true)) {
		t.Fatal("terms absent from binding")
	}
	sources[1]["terms"] = ""
	run(false)
	sources[1]["terms"] = "local test"
	spec["view"] = "audit"
	run(false)
	delete(spec, "view")
	spec["explored"] = []string{"unbound"}
	run(false)
	delete(spec, "explored")
	refs["held.txt"] = artifact.SHA256Hex(nil)
	run(false)
	refs["held.txt"] = artifact.SHA256Hex([]byte(reference))
	testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
	for _, name := range []string{"held.txt", "eval.jsonl", "train.jsonl", "request.json"} {
		if err := runEvaluationCommand("-seal-panel", input, "-suite-out", filepath.Join(root, name)); err == nil {
			t.Fatalf("allowed replacing %s", name)
		}
	}
	testcheck.WriteTextFile(t, root, "eval.jsonl", held+held)
	run(false)
}

// TestSealedTextControlsBindOnlyDevelopmentFamilies checks the public reader against a mixed corpus.
func TestSealedTextControlsBindOnlyDevelopmentFamilies(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root := roots.Datasets
	input, output := filepath.Join(root, "source.json"), filepath.Join(root, "controls.json")
	var train bytes.Buffer
	for i := range 100 {
		fmt.Fprintf(&train, `{"messages":[{"role":"user","content":"How does the subject%d in case %d work?"},{"role":"assistant","content":"The entry is recorded."}]}`+"\n", i, 1000+i)
	}
	source := func(path, body, use string) map[string]any {
		testcheck.WriteTextFile(t, root, path, body)
		return map[string]any{"path": path, "convention": "openai_messages", "sha256": artifact.SHA256Hex([]byte(body)), "terms": "local fixture", "use": use}
	}
	spec := map[string]any{"sources": []any{source("train.jsonl", train.String(), "train"), source("eval.jsonl", `{"messages":[{"role":"user","content":"How does the subject0 in case 1000 work?"},{"role":"assistant","content":"excluded"}]}`+"\n", "eval")}}
	run := func(valid bool, membership string, extra ...string) []byte {
		t.Helper()
		testcheck.NoError(t, jsonfile.Write(input, spec, 0600))
		args := []string{"-seal-panel", input, "-suite-out", output}
		if membership != "" {
			args = append(args, "-context-membership", membership)
		}
		err := runEvaluationCommand(append(args, extra...)...)
		if !valid {
			if err == nil {
				t.Fatal("accepted an unavailable membership or protocol")
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatal("refused request produced an output")
			}
			return nil
		}
		testcheck.NoError(t, err)
		data := testcheck.Must(os.ReadFile(output))(t)
		testcheck.NoError(t, os.Remove(output))
		return data
	}
	var sealed struct {
		Split    string
		Contexts int
		Views    map[string]struct {
			Membership string
			Families   int
		}
	}
	testcheck.NoError(t, json.Unmarshal(run(true, ""), &sealed))
	old := sealed.Views["development"].Membership
	run(false, old)
	spec["context_protocol"] = "case-number/v1"
	report := run(true, "")
	testcheck.NoError(t, json.Unmarshal(report, &sealed))
	if sealed.Contexts != 0 || bytes.Contains(report, []byte("subject")) || old == sealed.Views["development"].Membership {
		t.Fatalf("unbound controls or synthetic material counted as source %s", report)
	}
	for _, role := range []string{"fit", "audit", "comparison", "eval"} {
		run(false, sealed.Views[role].Membership)
		run(false, sealed.Views[role].Membership, "-context-measure", "recall")
	}
	run(false, old)
	dev := sealed.Views["development"]
	body := run(true, dev.Membership)
	var controls struct {
		ID                          artifact.ID
		Split, Membership, Protocol string
		Cases                       []struct {
			Conversation, Family, Question string
			Original, Relevant, Irrelevant struct{ Context, Answer, Field string }
		}
	}
	testcheck.NoError(t, json.Unmarshal(body, &controls))
	if !controls.ID.Valid() || controls.Split != sealed.Split || controls.Membership != dev.Membership || controls.Protocol != "case-number/v1" || len(controls.Cases) != dev.Families || bytes.Contains(body, []byte("subject0 ")) || !bytes.Equal(body, run(true, dev.Membership)) {
		t.Fatalf("unbound or leaking controls %s", body)
	}
	seen := map[string]bool{}
	for _, c := range controls.Cases {
		a, b, d := c.Original, c.Relevant, c.Irrelevant
		if seen[c.Family] || c.Conversation == "" || c.Question == "" || a.Answer == "" || a.Answer == b.Answer || a.Answer != d.Answer || a.Context == b.Context || a.Context == d.Context || b.Field != "case" || d.Field != "page" || len(a.Context) != len(d.Context) || len(a.Context) != len(b.Context) {
			t.Fatalf("mistaken control %+v", c)
		}
		seen[c.Family] = true
	}
	run(false, "", "-context-measure", "greedy")
	run(false, dev.Membership, "-context-measure", "other")
	type question struct {
		Name, Prompt        string
		Answers, Candidates []string
		Positive            []bool
	}
	var scored, greedy struct {
		Source string
		Cases  []question
	}
	testcheck.NoError(t, json.Unmarshal(run(true, dev.Membership, "-context-measure", "continuation"), &scored))
	testcheck.NoError(t, json.Unmarshal(run(true, dev.Membership, "-context-measure", "greedy"), &greedy))
	if len(scored.Cases) != 3*dev.Families || len(greedy.Cases) != len(scored.Cases) || scored.Source != controls.ID.String() || greedy.Source != scored.Source {
		t.Fatal("the two consumers have different controls")
	}
	for at, s := range scored.Cases {
		g := greedy.Cases[at]
		if s.Name != g.Name || s.Prompt != g.Prompt || len(s.Candidates) != 2 || len(s.Positive) != 2 || s.Positive[0] == s.Positive[1] || len(g.Answers) != 1 || s.Candidates[slices.Index(s.Positive, true)] != g.Answers[0] {
			t.Fatalf("mixed cases %+v and %+v", s, g)
		}
	}
	var recall struct {
		Source string
		Cases  []question
	}
	testcheck.NoError(t, json.Unmarshal(run(true, dev.Membership, "-context-measure", "recall"), &recall))
	if len(recall.Cases) != 5*dev.Families || recall.Source != scored.Source {
		t.Fatal("recall controls did not use the development panel")
	}
	for i, c := range recall.Cases {
		if len(c.Candidates) < 4 || !slices.IsSorted(c.Candidates) || len(c.Positive) != len(c.Candidates) || !slices.Contains(c.Positive, true) {
			t.Fatal("missing whole-answer controls", c)
		}
		if i < len(greedy.Cases) && c.Prompt != greedy.Cases[i].Prompt {
			t.Fatal("changed supplied question", c)
		}
	}
	spec["context_protocol"] = "other"
	run(false, "")
}
