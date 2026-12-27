package main

import (
	"testing"

	"overgo/internal/testcheck"
)

func TestBookStudioLegacyFindings(t *testing.T) {
	t.Parallel()
	report := testcheck.Must(legacyTakeReport([]byte(`{"id":"film","chapters":[{"scenes":[{"shots":[
 {"id":"a","transition_in":"cut","character_ids":["ann"],"camera":"close","attempts":[{"id":"one","qa_score":0.92,"qa_notes":"Rendered"},{"id":"two"}]},
 {"id":"b","mode":"continue","attempts":[{"id":"three"}]}]}]}]}`)))(t)
	cuts := report.Groups["transition"]["cut"]
	if len(report.Takes) != 3 || cuts.Takes != 2 || cuts.Unchecked != 2 || cuts.Codes["look_person"].Checked != 0 || report.Groups["transition"]["continuation"].Takes != 1 || report.Groups["size"]["unknown"].Takes != 3 || report.Groups["cast_count"]["1"].Takes != 2 {
		t.Fatalf("legacy render notes were misclassified: %+v", report)
	}
	if _, err := legacyTakeReport([]byte(`{"id":"script"}`)); err == nil {
		t.Fatal("accepted a non-project")
	}
}
