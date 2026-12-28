//go:build modeltest

package main

import (
	"maps"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/overgodbtest"
	"overgo/internal/server"
	"overgo/internal/testcheck"
)

// TestResearchTasksFromPinnedAMI checks the complete archive and every
// recording against the real transcription policy without loading a model.
func TestResearchTasksFromPinnedAMI(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	policy := testcheck.Must(server.LoadTranscriptionPolicy(roots.File(dataroot.TranscriptionPolicy)))(t)
	store := overgodbtest.Open(t, t.TempDir())
	ctx := t.Context()
	suite, counts := researchtest.AMI(t, roots, policy.Inspection, 8, func(doc dataset.SearchDocument, wave []byte) {
		testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: doc.Name, Artifacts: []artifact.Descriptor{{ID: doc.Media, Size: uint64(len(wave))}}}))(t)
		inspect := testcheck.Must(dataset.InspectAudio(ctx, store, wave, dataset.AudioPayloadOrigin{Container: doc.Media}, policy.Inspection))(t)
		if uint64(len(inspect.Samples)) != doc.Samples || inspect.Signal.Format.SampleRate != 16000 || inspect.Signal.Format.Channels != 1 {
			t.Fatalf("%s: %+v %s", doc.Name, inspect.Decision, inspect.DecodeError)
		}
	})
	testcheck.Must(evaluation.CompileGeneratedAnswer(suite))(t)
	wanted := researchtest.Counts{Meetings: 171, Overlap: 86, Usable: 86, Selected: 6, Entities: 508, Unusable: 25, CrossPart: 4, Indexed: 81, Prompted: 92, Questions: 306}
	if counts != wanted {
		t.Errorf("coverage %+v, want %+v", counts, wanted)
	}
	short, subset := researchtest.MeetingAudio(t, roots, policy.Inspection, 8, func(doc dataset.SearchDocument, wave []byte) {
		if doc.Samples > 1499*1280 {
			t.Fatal("speaker budget exceeded")
		}
	})
	if subset != counts || len(short.Cases) != len(suite.Cases) {
		t.Fatalf("speaker parts changed task coverage: %+v", subset)
	}
	for i, q := range short.Cases {
		original := suite.Cases[i]
		if q.Name != original.Name || q.Group != original.Group || q.Answers[0] != original.Answers[0] {
			t.Fatalf("speaker parts changed task %s", q.Name)
		}
	}
	t.Logf("speaker parts %d", len(short.Research))
	byMeeting := map[string]int{}
	var queries []string
	for _, doc := range suite.Research {
		queries = append(queries, doc.Name)
	}
	var found bool
	for _, q := range suite.Cases {
		byMeeting[q.Group]++
		queries = append(queries, q.Answers[0])
		// AMI ES2004a.B.ne.1 points to words10 in sync.101, 10.944 to
		// 14.737 s. The earlier disfluency marker occupies words3.
		if q.Name == "ES2004a.B.ne.1" {
			found = true
			_, accepted := q.Score(" Lights ", suite.Transforms)
			if !accepted || !strings.Contains(q.Prompt, "ES2004a/1 from sample 175104 to 235792") || !strings.Contains(q.Prompt, "dim the ___ so people can see") {
				t.Errorf("manual span changed: %+v", q)
			}
		}
	}
	if !found || !maps.Equal(byMeeting, map[string]int{"ES2004a": 52, "ES2004b": 50, "ES2014a": 33, "ES2014b": 89, "IS1009a": 24, "IS1009b": 58}) {
		t.Errorf("missing manual reference or meeting counts changed: %v", byMeeting)
	}
	// Independently query the actual BM25 index. Each locator must find
	// its own recording, and no answer may retrieve any document.
	search := testcheck.Must(curation.SearchDocuments(ctx, store, curation.SearchRequest{Documents: suite.Research, Queries: queries}))(t)
	if search.Corpus.DigestHex() != "7df64af69a5f6fdd964af2e022a9eef09c7c288608097c39b95ea0d910bc481c" || len(search.Ranks) != len(queries) {
		t.Fatalf("unexpected search corpus %s or ranks %d", search.Corpus, len(search.Ranks))
	}
	for i, row := range search.Ranks {
		if i >= len(suite.Research) {
			if len(row.Hits) != 0 {
				t.Errorf("answer %q retrieved %v", row.Query, row.Hits)
			}
		} else if len(row.Hits) == 0 || row.Hits[0].Name != row.Query {
			t.Errorf("%s returned %v", row.Query, row.Hits)
		}
	}
	t.Logf("coverage %+v groups %v recordings %d corpus %s", counts, byMeeting, len(suite.Research), search.Corpus)
}
