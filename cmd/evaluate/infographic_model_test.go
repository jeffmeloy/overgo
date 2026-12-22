//go:build modeltest

package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

// TestSenseNovaInfographicNative reads the 20 native pages from the original
// drawn-text study. This edition stored OCR text by content-addressed PNG name.
func TestSenseNovaInfographicNative(t *testing.T) {
	roots := replayRoots(t)
	base := roots.Dataset("drawn-text")
	read := func(file, pin string, dst any) {
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(base, file)))(t)
		if artifact.SHA256Hex(data) != pin {
			t.Fatalf("changed drawn-text evidence %s", file)
		}
		testcheck.NoError(t, json.Unmarshal(data, dst))
	}
	var pages struct {
		CodeCommit    string `json:"code_commit"`
		Model, Recipe string
		Files         map[string]string
	}
	read("sensenova/rendered.json", "7c822e5fa13744507129b3d835344d13778b3cf6a36cea93765689d74955ad3c", &pages)
	// Same model and dense-head recipe as TestFrozenSenseNovaGeneration.
	if pages.CodeCommit != "a6fd30147d6bb73e9f5137378c2cef227fe60e35" || pages.Model != "model:sha256:03a237541f9d21f2c0fd477e5f29b56fecaf5dfa26a8cadc8da69aa5e3a42476" ||
		pages.Recipe != "recipe:sha256:5a729e98ef825033d4073d0d0046ef3e63cfb6a519f8076bda01a29d151569ee" {
		t.Fatal("different native generator")
	}
	var suite struct {
		Readings struct{ Read map[string]string }
	}
	read("sensenova-read-suite.json", "0efaa17a4915d87ee61a57839f027ec11dcc1b53bf36a9fd32d560a3b6534948", &suite)
	// Independent transcription of the columns missed by OCR, left to
	// right. Keep these separate from the reader's own score.
	visual := map[string]string{
		"0b2b0802ea14160d7a35d072b3f7c73588a369c1d11a025757a27823f1c3e423.png": "3 minutes to steep\n80 degrees for green tea",
		"f0a9f8801fd04f1430118bf4451d5e1c675b0cc564dce4136860ed9dff4cfe40.png": "112 rainy days\n34 degrees on the hottest day\n19 days of snow",
	}
	names := map[string]string{}
	for name, id := range pages.Files {
		names[id] = name
	}
	fold := func(text string) string { return " " + strings.ToLower(strings.Join(strings.Fields(text), " ")) + " " }
	ocr, inspected := 0, 0
	for _, brief := range testcheck.Must(evaluation.PickDrawnText(len(pages.Files), 0))(t) {
		name := names[brief.ID]
		path := filepath.Join(base, "sensenova", name)
		data := testcheck.Must(artifact.ReadContentFile(path))(t)
		if artifact.SHA256Hex(data)+".png" != name || suite.Readings.Read[name] == "" {
			t.Fatalf("missing or changed page %s", brief.ID)
		}
		text := fold(suite.Readings.Read[name])
		for _, q := range brief.Questions {
			switch {
			case strings.Contains(text, fold(q.Answer)):
				ocr++
			case strings.Contains(fold(visual[name]), fold(q.Answer)):
				inspected++
			default:
				t.Errorf("%s missing requested text %q", brief.ID, q.Answer)
			}
		}
	}
	t.Logf("%d verified pages, %d OCR lines, %d additional lines by inspection", len(names), ocr, inspected)
}
