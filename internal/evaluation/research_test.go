package evaluation

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Speaker attribution admits at most 1499 frames of 80 ms at 16 kHz,
// the same limit as the AMI reader. One listen per part, with no overlap.
const listenWindow = 1499 * 1280

func recordingWindows(samples uint64, visit func(start, end uint64)) int {
	calls := 0
	for start := uint64(0); start < samples; {
		end := start + min(samples-start, uint64(listenWindow))
		visit(start, end)
		start = end
		calls++
	}
	return calls
}

var recordingTransforms = []string{TransformTrimSpace, transformLowercase}

func passageLocation(name, text, utterance, speaker string) GeneratedAnswerCase {
	return GeneratedAnswerCase{Name: name, Group: "libri", Prompt: fmt.Sprintf("Which utterance contains %q? Reply with the complete utterance ID and then the speaker ID, separated by one space. No other text.", text), Answers: []string{utterance + " " + speaker}, MaxTokens: 24}
}

func recordingMood(prompt, label string) GeneratedAnswerCase {
	return GeneratedAnswerCase{Name: "emotion", Group: "marco", Prompt: prompt + " Give only the emotion label.", Answers: []string{label}, MaxTokens: 24}
}

// Each clean draw is an independent sample from the same no-tools policy.
// Invert the probability of zero successes for a per-question upper bound.
func recordingScreen(q GeneratedAnswerCase, runs int, draw func(string, int) string) (bool, float64) {
	if runs <= 0 {
		return false, 1
	}
	for seed := range runs {
		if _, ok := q.Score(draw(q.Prompt, seed), recordingTransforms); ok {
			return false, 1
		}
	}
	return true, 1 - math.Pow(falseGain, 1/float64(runs))
}

// TestResearchTasksFromLabelledSources exercises the same wire contract as a
// no-tools arm. The modeltest reading checks the complete pinned corpus.
func TestResearchTasksFromLabelledSources(t *testing.T) {
	t.Parallel()
	t.Run("visual", func(t *testing.T) {
		suite := visualQuestions(t)
		testcheck.Must(CompileGeneratedAnswer(suite))(t)
		store := overgodbtest.Open(t, t.TempDir())
		for _, doc := range suite.Research {
			testutil.PublishArtifact(t, store, doc.Media)
		}
		report := visualSearch(t, store, suite)
		if len(suite.Cases) != 4 || len(report.Ranks) != 5 {
			t.Fatalf("got %d tasks for %d documents", len(suite.Cases), len(report.Ranks))
		}
		for i, row := range report.Ranks {
			if len(row.Hits) == 0 || row.Hits[0].Name != suite.Research[i].Name {
				t.Fatalf("query %q got %v", row.Query, row.Hits)
			}
			if i == len(suite.Cases) {
				continue // The clip is searchable but has no verified answer.
			}
			q, other := suite.Cases[i], suite.Cases[i^1]
			if len(row.Hits) < 2 || row.Hits[1].Name != other.Group || row.Hits[0].Name != q.Group {
				t.Fatalf("missing labelled neighbour for %q: %v", q.Prompt, row.Hits)
			}
			if _, ok := q.Score(other.Answers[0], suite.Transforms); ok {
				t.Errorf("%s accepted the neighbouring image's answer", q.Name)
			}
		}
		suite.Research[4].Passages[0].Text += " " + suite.Cases[0].Answers[0]
		if _, err := CompileGeneratedAnswer(suite); err == nil {
			t.Error("video snippet exposed a graded answer")
		}
	})
	t.Run("AMI", func(t *testing.T) {
		// Adapted from AMI ES2004a.B.ne.1, ES2004a.sync.101, participant abstracts
		// and topic ontology, https://groups.inf.ed.ac.uk/ami/ (CC BY 4.0).
		const source = `{"kind":"generated-answer","source":"ami","schema":"overgo/ami-entities/v1","transforms":["trim-space","lowercase"],
  "research":[
    {"name":"ES2004a/1","title":"ES2004a/1","media":"file:sha256:3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f","samples":16789675,
     "passages":[{"label":"opening","text":"This was the first meeting of our team, a new project was introduced - the ddesign, manufacture and distribution of a new remote control.","end_sample":16789675}]},
    {"name":"ES2014a/1","title":"ES2014a/1","media":"file:sha256:9d29e308566b8c7be4c328f4a2998e371e5f506384f111042ec91b465f7f792c","samples":18384214,
     "passages":[{"label":"drawing exercise","text":"In this introductory meeting","end_sample":18384214}]}],
  "cases":[{"name":"ES2004a.B.ne.1","group":"ES2004a","prompt":"In ES2004a/1 from sample 175104 to 235792, what words fill the blank in ‘dim the ___ so people can see’?","answers":["lights"],"max_tokens":8}]}`
		suite := testcheck.Must(CompileSuite([]byte(source), ListingAuthorities()))(t)
		store := overgodbtest.Open(t, t.TempDir())
		publishPlanFixtureAuthorities(t, store, suite.plan)
		for answer, want := range map[string]float64{" LIGHTS ": 1, "light": 0, "lights or lamps": 0, "": 0} {
			result := testcheck.Must(suite.execute(t.Context(), store, exactGenerator{pieces: []string{answer}}))(t)
			if result.Metrics[0].Value != want {
				t.Errorf("answer %q scored %v, want %v", answer, result.Metrics, want)
			}
		}
		for from, to := range map[string]string{
			"drawing exercise":             "drawing under LIGHTS.",
			"In this introductory meeting": "lights-out",
			"dim the":                      "lights dim the",
			`"group":"ES2004a"`:            `"group":"unknown"`,
			`"answers":["lights"]`:         `"answers":["blue remote"]`,
			`["lights"]`:                   `["lights","opening"]`,
			`"samples":16789675`:           `"samples":16789674`,
		} {
			changed := strings.Replace(source, from, to, 1)
			if _, err := CompileSuite([]byte(changed), ListingAuthorities()); err == nil {
				t.Errorf("admitted %q in place of %q", to, from)
			}
		}
		changed := strings.Replace(source, "drawing exercise", "closing", 1)
		if testcheck.Must(CompileSuite([]byte(changed), ListingAuthorities()))(t).Descriptor().Plan == suite.Descriptor().Plan {
			t.Error("research documents did not bind the plan")
		}
	})
	t.Run("long-recordings", func(t *testing.T) {
		// First test-clean utterance (LibriSpeech, CC BY 4.0) and the
		// emotionQA test annotation on Marco 001073 (Apache 2.0).
		q := passageLocation("first", "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "6930-75918-0000", "6930")
		emotion := recordingMood("How would you characterize the predominant mood conveyed by this recording?", "Suspenseful")
		for _, wrong := range []string{"6930-75918-0000", "6930-75918-0000 1320", "6930-75918-0001 6930"} {
			if _, ok := q.Score(wrong, recordingTransforms); ok {
				t.Errorf("credited %q", wrong)
			}
		}
		draws := func(prompt string, seed int) string {
			if prompt == q.Prompt && seed == 1 {
				return "6930-75918-0000 6930"
			}
			return "unknown"
		}
		if keep, _ := recordingScreen(q, 2, draws); keep {
			t.Fatal("kept an utterance a no-tools run identified")
		}
		keep, upper := recordingScreen(emotion, 2, draws)
		if !keep || upper != 1-math.Sqrt(falseGain) {
			t.Fatalf("two clean runs: kept %t, upper bound %g", keep, upper)
		}
		if keep, _ := recordingScreen(emotion, 0, draws); keep {
			t.Fatal("kept an unscreened question")
		}
		for _, item := range []struct {
			samples uint64
			calls   int
		}{{1, 1}, {listenWindow, 1}, {2 * listenWindow, 2}, {15381200, 9}, {10325760, 6}} {
			var end uint64
			calls := recordingWindows(item.samples, func(start, stop uint64) {
				if start != end || stop <= start || stop-start > listenWindow {
					t.Fatalf("window [%d,%d) after %d", start, stop, end)
				}
				end = stop
			})
			if calls != item.calls || end != item.samples {
				t.Errorf("covered %d of %d with %d calls", end, item.samples, calls)
			}
		}
	})
}

// Counts checked against the original problem figures, not model-written
// solutions. Each adjacent pair asks for the same fact on different images.
// Keep the query in the question and the file identity out of it.
func visualQuestions(t *testing.T) GeneratedAnswerSuite {
	t.Helper()
	suite := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "overgo/visual-counts/v1", Source: "MathNet and Monet-SFT-125K", Transforms: []string{TransformTrimSpace}}
	const tiles = "How many individual tiles are shown in total?"
	const points = "How many distinct capital letters label points in the diagram?"
	for _, item := range []struct{ name, title, text, digest, question, answer string }{
		// MathNet South Korea 0eu5, four rows of four. Monet Zebra_CoT_geometry sample 4, thirteen blue and six green.
		{"0eu5", "Korean tile wall", "Neighbouring tiles share an edge.", "bb5416c10340c07f25bd85a6e420958b555f5a04020eaaad1e389a8bd89f0919", tiles, "16"},
		{"zebra-4", "Hexagonal tile mosaic", "Blue and green tiles form a pattern.", "eea3d025bbd2ecb5519b76d13cef472c6853dd7924eea85108cde330f14e6091", tiles, "19"},
		// MathNet Nordic 0a7r has A B C O P Q R. Monet sample 9 has A B C D O.
		{"0a7r", "Nordic circle construction", "Perpendicular lines and a circle.", "6ee025e816cda45088a19f3bd700cd46f2352fcb19c80c500f35d8ace4129a20", points, "7"},
		{"zebra-9", "Circle chord exercise", "A diameter and a chord of a circle.", "b626a4db459c6db915724911d99f17492eadc014dcc92aa24eebc6a9036fd15b", points, "5"},
		{"8nPMlW5NZSo-Scene-0035", "Conic sections video", "A diagram of a cone with coloured sections.", "310fde156d8123fa5026184fc6dd30520209c1d5c46d1cd67bf816c7bd9109d4", "", ""},
	} {
		id := testcheck.Must(artifact.ParseID("file:sha256:" + item.digest))(t)
		suite.Research = append(suite.Research, dataset.SearchDocument{Name: item.name, Title: item.title, Media: id, Passages: []dataset.Passage{{Label: "diagram", Text: item.text, Page: 1}}})
		if item.question != "" {
			suite.Cases = append(suite.Cases, GeneratedAnswerCase{Name: item.name, Group: item.name, Prompt: "Find “" + item.title + "”. " + item.question + " Reply with digits only.", Answers: []string{item.answer}, MaxTokens: 8})
		}
	}
	return suite
}

func visualSearch(t *testing.T, store *overgodb.Store, suite GeneratedAnswerSuite) curation.SearchReport {
	t.Helper()
	var queries []string
	for i, doc := range suite.Research {
		query := doc.Title
		if i < len(suite.Cases) {
			_, quoted, ok := strings.Cut(suite.Cases[i].Prompt, "“")
			title, _, closed := strings.Cut(quoted, "”")
			if !ok || !closed || title != doc.Title {
				t.Fatalf("missing document query in %q", suite.Cases[i].Prompt)
			}
			query = title
		}
		queries = append(queries, query)
	}
	return testcheck.Must(curation.SearchDocuments(t.Context(), store, curation.SearchRequest{Documents: suite.Research, Queries: queries}))(t)
}
