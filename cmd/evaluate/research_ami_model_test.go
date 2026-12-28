//go:build modeltest

package main

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/hostmath"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/roundoff"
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
	// Run serially, releasing the smaller encoder before opening the reader.
	t.Run("pooled", pooledRetrieval)
	t.Run("tokens", tokenRetrieval)
}

func pooledRetrieval(t *testing.T) {
	// Serial. One resident encoder serves all twelve meetings.
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	sets := researchtest.RetrievalMeetings(t, roots)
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
	readings := measureRetrieval(t, r, sets, 12, 429, 74, func(docs []dataset.SearchDocument) pageRanker {
		var vectors [][]float32
		for _, doc := range docs {
			vectors = append(vectors, encode(pageText(doc)))
		}

		return func(q string, _ []curation.LexicalHit) []curation.LexicalHit {
			query := encode(q)
			ranked := make([]curation.LexicalHit, len(vectors))
			for j, v := range vectors {
				ranked[j] = curation.LexicalHit{Name: docs[j].Name, Score: evaluation.Cosine(query, v)}
			}
			return ranked
		}
	})
	if readings[0].Reference.Solved != 57 || readings[1].Verdict != "gain" {
		t.Fatal("changed lexical reference or no signal over permuted vectors", readings)
	}
}

type pageRanker func(string, []curation.LexicalHit) []curation.LexicalHit

// tokenRetrieval uses one fixed residual tap, a
// quarter of the way through the reader's 32 layers. Compare MaxSim at
// two pages against BM25 and rotated bindings on seven untouched teams.
// Fit moments to each meeting's pages only. No tuning or stored states.
// Concept: bigattichouse/Platonic-Context at 5b5672ab.
func tokenRetrieval(t *testing.T) {
	// Serial. Hold one reader while scoring each meeting in isolation.
	sets := researchtest.TokenMeetings(t, testcheck.Must(dataroot.Resolve())(t))
	r := openSolverFixture(t, modeltest.Directory(t, "Qwen3.5-4B"), solverBaseID)
	const width = 2560
	encode := func(text string) []float32 {
		t.Helper()
		ids := testcheck.Must(r.TokenizeText(text, false, false))(t)
		tap := testcheck.Must(r.ExtractLayerInputs(t.Context(), ids, []int32{8}))(t)
		if w, rows, ok := tap.MatrixExtents(); !ok || w != width || rows != len(ids) {
			t.Fatal("incomplete reader token states")
		}
		out := tap.Data[:0]
		for i, id := range ids {
			piece := testcheck.Must(r.TokenPiece(id))(t)
			if strings.IndexFunc(piece, func(c rune) bool { return unicode.IsLetter(c) || unicode.IsNumber(c) }) >= 0 {
				out = append(out, tap.Data[i*width:(i+1)*width]...)
			}
		}
		if len(out) == 0 {
			t.Fatal("no word tokens")
		}
		return out
	}
	readings := measureRetrieval(t, r, sets, 7, 262, 50, func(docs []dataset.SearchDocument) pageRanker {
		var pages [][]float32
		var mean, variance [width]float64
		var n int
		for _, doc := range docs {
			page := encode(strings.TrimPrefix(pageText(doc), doc.Title+"\n"))
			pages = append(pages, page)
			for row := range slices.Chunk(page, width) {
				n++
				for j, v := range row {
					delta := float64(v) - mean[j]
					mean[j] += delta / float64(n)
					variance[j] += delta * (float64(v) - mean[j])
				}
			}
		}
		var scale [width]float64
		for j, sum := range variance {
			if sum > 0 {
				scale[j] = math.Sqrt(float64(n) / sum)
			}
		}
		unit := func(states []float32) []float32 {
			for row := range slices.Chunk(states, width) {
				for j, v := range row {
					row[j] = float32((float64(v) - mean[j]) * scale[j])
				}
			}
			return hostmath.L2NormForward(states, len(states)/width, width, 0)
		}
		for i, page := range pages {
			pages[i] = unit(page)
		}
		return func(q string, _ []curation.LexicalHit) []curation.LexicalHit {
			query := unit(encode(q))
			rows := len(query) / width
			ranked := make([]curation.LexicalHit, len(pages))
			for j, page := range pages {
				cols := len(page) / width
				scores := make([]float32, rows*cols)
				hostmath.Linear(scores, query, page, rows, width, cols)
				var sum float64
				for row := range slices.Chunk(scores, cols) {
					sum += float64(slices.Max(row))
				}
				ranked[j] = curation.LexicalHit{Name: docs[j].Name, Score: sum / float64(rows)}
			}
			return ranked
		}
	})
	if readings[0].Reference.Solved != 34 || readings[1].Verdict != "gain" {
		t.Fatal("changed lexical reference or no signal over permuted tokens", readings)
	}
}

func pageText(doc dataset.SearchDocument) string {
	parts := []string{doc.Title}
	for _, p := range doc.Passages {
		parts = append(parts, p.Text)
	}
	return strings.Join(parts, "\n")
}

// BM25 is still the active first stage. Rank at most eight of its
// matches per query. Return two pages per query in every arm.
// Rotation stays inside that shortlist and never moves a score to itself.
func TestResearchRerankerAgainstBM25(t *testing.T) {
	// Serial. One resident model scores the full panel.
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	const folder = "Qwen3-Reranker-0.6B-Q8_0"
	path := roots.References(folder, "qwen3-reranker-0.6b-q8_0.gguf")
	var source struct {
		ID, SHA  string
		CardData struct{ License string }
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(roots.References(folder, "source.json")))(t), &source))
	if source.ID != "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF" || source.SHA != "a02f48bb4f057028298c21fa033da2b30d7742d5" || source.CardData.License != "apache-2.0" {
		t.Fatal("reranker source or licence changed")
	}
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	id, _, err := memo.Identify(ctx, path, artifact.KindFile)
	testcheck.NoError(t, err)
	if id.DigestHex() != "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48" {
		t.Fatal("changed reranker", id)
	}
	start := time.Now()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	defer loaded.Close()
	r := testcheck.Must(inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{}))(t)
	defer r.Close()
	if !r.SupportsRank() {
		t.Fatal("missing classifier")
	}
	t.Logf("reranker %s load %v", r.ModelID(), time.Since(start))
	score := func(q, doc string) float64 {
		result := testcheck.Must(r.RankPair(ctx, q, doc))(t)
		// softmaxScores rounds each exponential, the shared reciprocal
		// and each product to float32. Sum in float64 and allow four
		// unit roundoffs for the three rounding steps and their products.
		if len(result.Scores) != 2 || !slices.Equal(result.Labels, []string{"yes", "no"}) ||
			!(math.Abs(float64(result.Scores[0])+float64(result.Scores[1])-1) <= 4*roundoff.F32) {
			t.Fatal("unexpected relevance head", result)
		}
		return float64(result.Scores[0])
	}
	const probe = "What city is the capital of France?"
	if !(score(probe, "The capital of France is Paris.") > score(probe, "Copper is used in electrical wiring.")) {
		t.Fatal("reversed or inert classifier")
	}
	var calls int
	readings := measureRetrieval(t, r, researchtest.RerankMeetings(t, roots), 12, 439, 73, func(docs []dataset.SearchDocument) pageRanker {
		text := map[string]string{}
		for _, doc := range docs {
			text[doc.Name] = pageText(doc)
		}
		return func(q string, hits []curation.LexicalHit) []curation.LexicalHit {
			ranked := slices.Clone(hits[:min(8, len(hits))])
			for i, h := range ranked {
				ranked[i].Score = score(q, text[h.Name])
				calls++
			}
			return ranked
		}
	})
	if calls != 584 || readings[0].Reference.Solved != 56 || readings[1].Verdict != "gain" {
		t.Fatal("changed shortlist, lexical reference or no signal over shuffled ranker", calls, readings)
	}
	t.Log("query/page pairs scored", calls)
}

func measureRetrieval(t *testing.T, r *inference.Runner, sets []researchtest.RetrievalSet, wantGroups, wantPages, wantQueries int, index func([]dataset.SearchDocument) pageRanker) [2]evaluation.ArmReading {
	var readings [2]evaluation.ArmReading
	t.Helper()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	var start time.Time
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
		rank := index(set.Documents)
		indexing += time.Since(start)
		pages += len(set.Documents)
		var totals [3]int
		for i, q := range set.Queries {
			start = time.Now()
			ranked := rank(q, report.Ranks[i].Hits)
			for _, hit := range ranked {
				if math.IsNaN(hit.Score) || math.IsInf(hit.Score, 0) {
					t.Fatal("invalid score")
				}
			}
			order := func(a, b curation.LexicalHit) int { return embedding.RankScores(a.Score, b.Score, a.Name, b.Name) }
			// Rotate the binding before sorting. Apply the same tie rule.
			permuted := slices.Clone(ranked)
			for j := range permuted {
				permuted[j].Name = ranked[(j+len(ranked)/2)%len(ranked)].Name
			}
			slices.SortFunc(ranked, order)
			search += time.Since(start)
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
		t.Logf("%s corpus=%s hits BM25/permuted/candidate=%v of %d", set.Group, report.Corpus, totals, len(set.Queries))
	}
	if len(sets) != wantGroups || pages != wantPages || len(pairs[0]) != wantQueries {
		t.Fatalf("changed coverage %d %d %d", len(sets), pages, len(pairs[0]))
	}
	qualifies := true
	for j, control := range []string{"BM25", "permuted"} {
		reading := testcheck.Must(evaluation.CompareModelArms("ami/"+control, "public summaries, training overlap possible", pairs[j], len(pairs)))(t)
		if reading.Power.Pairs != len(sets) || reading.Power.Alpha != evaluation.SignPower(len(sets)).Alpha/float64(len(pairs)) {
			t.Fatal("wrong family or grouping")
		}
		readings[j] = reading
		qualifies = qualifies && reading.Verdict == "gain"
		t.Logf("vs %s hit counts %d -> %d wins %d losses %d ties %d p=%g", control, reading.Reference.Solved, reading.Candidate.Solved, reading.Wins, reading.Losses, reading.Ties, reading.GainTail)
	}
	t.Logf("qualified %t lexical build+search %s candidate index %s query+rank %s peak device %d host RSS %d misses BM25/permuted/candidate %v", qualifies, lexical, indexing, search, testcheck.Must(r.DeviceMemoryStats())(t).PeakBytes, testcheck.Must(processmeasure.SelfPeakWorkingSet())(t), misses)
	return readings
}
