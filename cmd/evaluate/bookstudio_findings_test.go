package main

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestBookStudioLegacyFindings(t *testing.T) {
	t.Parallel()
	report := testcheck.Must(legacyTakeReport(t.Context(), []byte(`{"id":"film","chapters":[{"scenes":[{"shots":[
 {"id":"a","transition_in":"cut","character_ids":["ann"],"camera":"close","attempts":[{"id":"one","qa_score":0.92,"qa_notes":"Rendered"},{"id":"two"}]},
 {"id":"b","mode":"continue","attempts":[{"id":"three"}]}]}]}]}`), ""))(t)
	cuts := report.Groups["transition"]["cut"]
	if len(report.Takes) != 3 || cuts.Takes != 2 || cuts.Unchecked != 2 || cuts.Codes["look_person"].Checked != 0 || report.Groups["transition"]["continuation"].Takes != 1 || report.Groups["size"]["unknown"].Takes != 3 || report.Groups["cast_count"]["1"].Takes != 2 {
		t.Fatalf("legacy render notes were misclassified: %+v", report)
	}
	if _, err := legacyTakeReport(t.Context(), []byte(`{"id":"script"}`), ""); err == nil {
		t.Fatal("accepted a non-project")
	}
	// Neither a stale diagnostic nor an inconsistent transition should
	// send the reader to a different file to fill a missing boundary.
	dir := t.TempDir()
	for shot, want := range map[string]string{
		`"selected_attempt_id":"new"`:                                                                                 "missing selected take",
		`"selected_attempt_id":"old","mode":"continue","transition_in":"cut"`:                                         "conflicting",
		`"selected_attempt_id":"old","mode":"continue","transition_in":"continuous_latent","parent_shot_id":"absent"`: "conflicting",
	} {
		raw := []byte(`{"id":"film","chapters":[{"scenes":[{"shots":[{"id":"b",` + shot + `,"attempts":[{"id":"old","video_path":"wrong.mp4","seam_diagnostic":{"status":"warning"}}]}]}]}]}`)
		if _, err := legacyTakeReport(t.Context(), raw, dir); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%s: got %v, want %s", shot, err, want)
		}
	}
}
