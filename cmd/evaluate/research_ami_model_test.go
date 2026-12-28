//go:build modeltest

package main

import (
	"maps"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/server"
	"overgo/internal/servingtest"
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

// TestResearchVectorRetrievalAgainstBM25 measures hit rate at two pages.
// Each linked summary sentence is one query in its own meeting. Score a hit
// if either page contains any human-linked act. Flip whole meetings, testing
// both comparisons at half the false-gain budget. No training or tuning.
func TestResearchVectorRetrievalAgainstBM25(t *testing.T) {
	// Serial. One resident encoder serves all twelve meetings.
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	sets := researchtest.RetrievalMeetings(t, roots)
	store := overgodbtest.Open(t, t.TempDir())
	start := time.Now()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, roots.References("Qwen3-VL-Embedding-2B"), recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	defer loaded.Close()
	r := testcheck.Must(inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{}))(t)
	defer r.Close()
	if r.ModelID().String() != "model:sha256:eec615e0ef4cd670d88f3fff347ba29e2435ceb684899505c820d485866a2e20" {
		t.Fatal("changed retrieval encoder", r.ModelID())
	}
	t.Logf("encoder %s load %v", r.ModelID(), time.Since(start))
	encode := func(text string) []float32 {
		t.Helper()
		prompt, rendered, err := r.EmbeddingPrompt(text, nil)
		testcheck.NoError(t, err)
		if !rendered {
			t.Fatal("missing embedding template")
		}
		ids := testcheck.Must(r.TokenizeText(prompt, true, true))(t)
		out := testcheck.Must(r.EmbedTokensAdvanced(ctx, ids, modelapi.EmbeddingOptions{Pooling: modelapi.EmbeddingPoolingLast, Normalize: 2}))(t)
		if len(out.Vectors) != 1 || out.Tokens != len(ids) {
			t.Fatal("incomplete embedding")
		}
		return out.Vectors[0]
	}
	var pairs [2][]evaluation.PairedTask
	var misses [3][]string
	var pages int
	var lexical, indexing, search time.Duration
	for _, set := range sets {
		start = time.Now()
		report := testcheck.Must(curation.SearchDocuments(ctx, store, curation.SearchRequest{Documents: set.Documents, Queries: set.Queries}))(t)
		lexical += time.Since(start)
		locs := map[string]dataset.PassageLocator{}
		testcheck.NoError(t, dataset.ReadSearchCorpus(ctx, store, report.Corpus, func(a dataset.Asset, d dataset.SearchDocument) error {
			locs[d.Name] = a.Locate(1, d.Passages[0])
			return nil
		}))
		for _, doc := range set.Documents {
			first := testcheck.Must(dataset.ResolvePassage(ctx, store, report.Corpus, locs[doc.Name]))(t)
			if first != doc.Passages[0] {
				t.Fatal("page locator failed round trip", doc.Name)
			}
		}
		start = time.Now()
		var vectors [][]float32
		for _, doc := range set.Documents {
			parts := []string{doc.Title}
			for _, p := range doc.Passages {
				parts = append(parts, p.Text)
			}
			vectors = append(vectors, encode(strings.Join(parts, "\n")))
		}
		indexing += time.Since(start)
		pages += len(vectors)
		var totals [3]int
		for i, q := range set.Queries {
			start = time.Now()
			query := encode(q)
			ranked := make([]curation.LexicalHit, len(vectors))
			for j, v := range vectors {
				score := evaluation.Cosine(query, v)
				if math.IsNaN(score) || math.IsInf(score, 0) {
					t.Fatal("non-finite score")
				}
				ranked[j] = curation.LexicalHit{Name: set.Documents[j].Name, Score: score}
			}
			order := func(a, b curation.LexicalHit) int { return embedding.RankScores(a.Score, b.Score, a.Name, b.Name) }
			// Rotate the binding before sorting. Apply the same tie rule.
			permuted := slices.Clone(ranked)
			slices.SortFunc(ranked, order)
			search += time.Since(start)
			for j := range permuted {
				permuted[j].Name = set.Documents[(j+len(vectors)/2)%len(vectors)].Name
			}
			slices.SortFunc(permuted, order)
			var attempts [3]evaluation.ArmAttempt
			for arm, hits := range [][]curation.LexicalHit{report.Ranks[i].Hits, permuted, ranked} {
				if len(hits) < 2 || hits[0].Name == hits[1].Name {
					t.Fatal("short or duplicate ranking", set.IDs[i])
				}
				for _, hit := range hits[:2] {
					loc := locs[hit.Name]
					if loc.Document != hit.Name || !loc.Revision.Valid() {
						t.Fatal("lost passage locator", hit.Name)
					}
					if set.Relevant[i][loc.Document] {
						attempts[arm].Solved = true
					}
				}
				if attempts[arm].Solved {
					totals[arm]++
				} else {
					misses[arm] = append(misses[arm], set.IDs[i])
				}
			}
			for j := range pairs {
				pairs[j] = append(pairs[j], evaluation.PairedTask{ID: set.IDs[i], Group: set.Group, Reference: attempts[j : j+1], Candidate: attempts[2:]})
			}
		}
		t.Logf("%s corpus=%s hits BM25/permuted/vector=%v of %d", set.Group, report.Corpus, totals, len(set.Queries))
	}
	if len(sets) != 12 || pages != 429 || len(pairs[0]) != 74 {
		t.Fatalf("changed coverage %d %d %d", len(sets), pages, len(pairs[0]))
	}
	qualifies := true
	for j, control := range []string{"BM25", "permuted"} {
		reading := testcheck.Must(evaluation.CompareModelArms("ami/"+control, "public summaries, training overlap possible", pairs[j], len(pairs)))(t)
		if reading.Power.Pairs != len(sets) || reading.Power.Alpha != evaluation.SignPower(len(sets)).Alpha/float64(len(pairs)) {
			t.Fatal("wrong family or grouping")
		}
		if j == 0 && reading.Reference.Solved != 57 || j == 1 && reading.Verdict != "gain" {
			t.Fatal("changed lexical reference or no signal over permuted vectors", reading)
		}
		qualifies = qualifies && reading.Verdict == "gain"
		t.Logf("vs %s hit counts %d -> %d wins %d losses %d ties %d p=%g", control, reading.Reference.Solved, reading.Candidate.Solved, reading.Wins, reading.Losses, reading.Ties, reading.GainTail)
	}
	t.Logf("qualified %t lexical build+search %s vector index %s query+rank %s peak device %d host RSS %d misses BM25/permuted/vector %v", qualifies, lexical, indexing, search, testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t), misses)
}
