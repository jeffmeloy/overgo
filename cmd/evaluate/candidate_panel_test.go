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
