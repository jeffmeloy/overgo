package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestStructuredMediaReportProjection holds the media report to the checkout's validation index, assertion contracts
// and image/video protocol, copied beside coverage documents that accept nothing, over a store of the test's own: the
// report keeps every declared check's scope, provenance and repair owner and every protocol case's scope, gap and
// owner, and its markdown renders the projection it encodes. A protocol with an empty or duplicated denominator or
// assertion, a case outside image and video generation, or an output's geometry or timing out of range is refused; a
// case whose run the store holds keeps its own recipe beside a replacement activation, and one whose run it lacks gains
// no credit. Which checks the live store's receipts passed, and which runs it retains, are measurements, the
// scorecard's to report.
func TestStructuredMediaReportProjection(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, path := range []string{mediaValidationPath, mediaAssertionsPath, imageVideoProtocolPath} {
		data := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), path)))(t)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(root, path)), 0o700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, path), data, 0o600))
	}
	writeEmptyAcceptedCoverage(t, root)
	roots, store := overgodbtest.DataRoot(t)
	t.Run("shared retained projection", func(t *testing.T) {
		assertStructuredMediaReport(t, root, roots.Store)
	})
	t.Run("protocol counterexamples", func(t *testing.T) {
		assertStructuredMediaProtocol(t, root, store)
	})
}

func assertStructuredMediaReport(t *testing.T, root, storePath string) {
	t.Helper()
	output := testcheck.Must(generateMediaReport(root, storePath))(t)
	var value mediaProjection
	testcheck.NoError(t, json.Unmarshal(output.JSON, &value))
	var index mediaValidationIndex
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, mediaValidationPath), &index))
	var protocol imageVideoProtocol
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, imageVideoProtocolPath), &protocol))
	if value.Validation == nil || value.Protocol == nil || len(value.Validation.Checks) != len(index.Checks) || len(value.Protocol.Cases) != len(protocol.Cases) || value.Counts.Activations != len(value.Rows) {
		t.Fatal("declared denominator omitted or totals disagree")
	}
	if value.Validation.Passed+value.Validation.Unresolved != len(index.Checks) {
		t.Fatal("a declared check is neither passed nor unresolved", value.Validation)
	}
	for i, check := range value.Validation.Checks {
		declared := index.Checks[i]
		if check.Evidence != declared.Evidence || check.PriorEvidence != declared.PriorEvidence || check.Scope != declared.Scope || check.Source != cmp.Or(declared.Source, index.Source) ||
			!maps.Equal(check.SourceFiles, declared.SourceFiles) || !maps.Equal(check.Harness, declared.Harness) || len(check.Assertions) == 0 || check.RepairOwner == "" {
			t.Fatal("lost assertion scope, provenance or repair ownership", check.Name)
		}
	}
	if value.Validation.PriorCapacity != index.PriorCapacity {
		t.Fatal("prior capacity checkpoint lost")
	}
	for i, cell := range value.Protocol.Cases {
		if cell.ID != protocol.Cases[i].ID || cell.Model != protocol.Cases[i].Model || cell.Task != protocol.Cases[i].Task || cell.Run != protocol.Cases[i].Run || !slices.Equal(cell.Outputs, protocol.Cases[i].Outputs) || cell.Gap == "" || cell.RepairOwner == "" {
			t.Fatal("lost protocol scope or inferred current acceptance", cell.ID)
		}
	}
	for _, row := range value.Rows {
		if row.GenerationGap == "" || row.RepairOwner == "" {
			t.Fatal("activation-only row gained generation acceptance")
		}
	}
	var rendered bytes.Buffer
	writeMediaValidation(&rendered, value.Validation)
	writeMediaProtocol(&rendered, value.Protocol)
	if !bytes.Contains(output.Markdown, rendered.Bytes()) {
		t.Fatal("human report differs from typed evidence projection")
	}
}

func assertStructuredMediaProtocol(t *testing.T, root string, store artifact.Repository) {
	t.Helper()
	var protocol imageVideoProtocol
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, imageVideoProtocolPath), &protocol))
	write := func(value imageVideoProtocol) string {
		t.Helper()
		fixture := t.TempDir()
		path := filepath.Join(fixture, imageVideoProtocolPath)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
		raw := testcheck.Must(json.Marshal(value))(t)
		testcheck.NoError(t, os.WriteFile(path, raw, 0600))
		return fixture
	}
	for name, mutate := range map[string]func(*imageVideoProtocol){
		"empty denominator":  func(p *imageVideoProtocol) { p.Cases = nil },
		"duplicate case":     func(p *imageVideoProtocol) { p.Cases = append(p.Cases, p.Cases[0]) },
		"missing assertions": func(p *imageVideoProtocol) { p.RequiredChecks = nil },
		"duplicate assertion": func(p *imageVideoProtocol) {
			p.RequiredChecks = append(slices.Clone(p.RequiredChecks), p.RequiredChecks[0])
		},
		"task scope":          func(p *imageVideoProtocol) { p.Cases[0].Task = recipe.TaskInference },
		"negative width":      func(p *imageVideoProtocol) { p.Cases[0].Observations[0].Width = -1 },
		"zero height":         func(p *imageVideoProtocol) { p.Cases[0].Observations[0].Height = 0 },
		"empty frames":        func(p *imageVideoProtocol) { p.Cases[0].Observations[0].Frames = 0 },
		"negative frame rate": func(p *imageVideoProtocol) { p.Cases[0].Observations[0].FPS = -1 },
		"negative delay":      func(p *imageVideoProtocol) { p.Cases[0].Observations[0].Delay = -1 },
	} {
		t.Run(name, func(t *testing.T) {
			changed := protocol
			changed.Cases = slices.Clone(protocol.Cases)
			changed.Cases[0].Observations = slices.Clone(protocol.Cases[0].Observations)
			mutate(&changed)
			if _, err := projectMediaProtocol(t.Context(), write(changed), store, nil); err == nil {
				t.Fatal("invalid protocol accepted")
			}
		})
	}
	first := protocol.Cases[0]
	run := testcheck.Must(runrecord.NewRun(first.Recipe, runrecord.OutcomeSucceeded, first.Inputs, first.Outputs, ""))(t)
	for _, id := range slices.Concat([]artifact.ID{first.Recipe}, first.Inputs, first.Outputs) {
		testutil.PublishArtifact(t, store, id)
	}
	batch := testcheck.Must(artifact.NewDocumentBatch("protocol/retained-run", []artifact.Content{testcheck.Must(run.Content())(t)}, run.Lineage(), nil))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	retained := protocol
	retained.Cases = slices.Clone(protocol.Cases)
	retained.Cases[0].Run = run.ID
	other := testutil.ArtifactID(t, artifact.KindRecipe, "replacement active recipe")
	rows := []mediaProjectionRow{{Model: first.Model, Task: first.Task, Recipe: other}}
	projected, err := projectMediaProtocol(t.Context(), write(retained), store, rows)
	if err != nil || !projected.Cases[0].Retained || projected.Cases[0].CurrentRecipe != other || projected.Cases[0].Recipe != first.Recipe || !strings.Contains(projected.Cases[0].Gap, "different recipe") {
		t.Fatal("replacement activation overwrote historical authority", err)
	}
	retained.Cases[0].Run = testutil.ArtifactID(t, artifact.KindRun, "missing retained generation")
	projected, err = projectMediaProtocol(t.Context(), write(retained), store, rows)
	if err != nil || projected.Cases[0].Retained || projected.Cases[0].Gap == "" || projected.Retained >= len(protocol.Cases) {
		t.Fatal("missing run gained evidence credit", err)
	}
}
