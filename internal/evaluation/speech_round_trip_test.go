package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// echoSpeaker is a speech session whose judge hears exactly what a script says.
type echoSpeaker struct {
	heard    map[string]string
	judge    string
	identity artifact.ID
}

func (s echoSpeaker) RoundTrip(_ context.Context, text, _ string, _ int64) (string, error) {
	heard, known := s.heard[text]
	if !known {
		return "", errors.New("no script for the text")
	}
	return heard, nil
}

func (s echoSpeaker) Judge() string { return s.judge }

func (s echoSpeaker) JudgeRecipe() artifact.ID { return s.identity }

// fadingSpeaker is an echoSpeaker whose judge hears the first texts it is read, as many as clear, and nothing of any
// after: a suite it reads twice is heard otherwise the second time.
type fadingSpeaker struct {
	echoSpeaker
	clear int
	trips *int
}

func (s fadingSpeaker) RoundTrip(ctx context.Context, text, voice string, seed int64) (string, error) {
	if *s.trips++; *s.trips > s.clear {
		return "", nil
	}
	return s.echoSpeaker.RoundTrip(ctx, text, voice, seed)
}

func (echoSpeaker) Generate(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	return nil, "", errors.New("a speech session generates no text")
}

func (echoSpeaker) ScoreContinuations(context.Context, string, []string) ([]sequencescore.Score, error) {
	return nil, errors.New("a speech session scores no continuation")
}

// TestSpeechRoundTripScoresTheWordsThatSurviveTheTrip holds the report to the
// edit distance of what the judge heard to the text, over the texts' words, with
// the capitals and punctuation of the text ignored, and refuses a session whose
// judge is not the suite's.
func TestSpeechRoundTripScoresTheWordsThatSurviveTheTrip(t *testing.T) {
	t.Parallel()
	judge := planID(t, artifact.KindRecipe, "recognizer-a-v1")
	suite := SpeechRoundTripSuite{Kind: speechRoundTripKind, Schema: "fixture/v1", Source: "fixture", Voice: "alba", Seed: 7, Judge: "recognizer-a", JudgeRecipe: judge, Cases: []SpeechRoundTripCase{
		{Name: "exact", Text: "He hoped there would be stew."},
		{Name: "two wrong", Text: "The cat sat on the mat."},
	}}
	compiled := testcheck.Must(compileSpeechRoundTrip(suite))(t)
	authorities := ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
		CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"),
		Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
	}
	plan := testcheck.Must(bindSpeechRoundTrip(compiled, authorities))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	speaker := echoSpeaker{judge: "recognizer-a", identity: judge, heard: map[string]string{
		"He hoped there would be stew.": "he hoped there would be stew",
		"The cat sat on the mat.":       "the bat sat on mat",
	}}
	report := testcheck.Must(evaluateSpeechRoundTrip(t.Context(), store, speaker, compiled, plan))(t)
	// The first case is exact; the second, six words, loses "cat" to "bat" and the second "the".
	if report.Words != 12 || report.Errors != 2 || report.WordErrorRate != 2.0/12.0 ||
		report.Observations[0].Errors != 0 || report.Observations[1].Errors != 2 {
		t.Fatalf("report = %+v, want 2 errors in 12 words", report)
	}
	other := speaker
	other.judge = "recognizer-b"
	if _, err := evaluateSpeechRoundTrip(t.Context(), store, other, compiled, plan); err == nil {
		t.Fatal("a session judged by another recognizer was evaluated")
	}
	for _, identity := range []artifact.ID{{}, planID(t, artifact.KindRecipe, "recognizer-a-v2")} {
		other = speaker
		other.identity = identity
		if _, err := evaluateSpeechRoundTrip(t.Context(), store, other, compiled, plan); err == nil {
			t.Fatal("a same-named judge with missing or changed recipe identity was evaluated")
		}
	}
	changed := suite
	changed.JudgeRecipe = planID(t, artifact.KindRecipe, "recognizer-a-v2")
	if alternate, err := compileSpeechRoundTrip(changed); err != nil || alternate.identity == compiled.identity {
		t.Fatalf("judge replacement did not change the evaluation identity: %v", err)
	}
	changed.JudgeRecipe = planID(t, artifact.KindModel, "wrong-kind")
	if _, err := compileSpeechRoundTrip(changed); err == nil {
		t.Fatal("a model identity was accepted as a complete judge recipe")
	}
	if _, err := evaluateSpeechRoundTrip(t.Context(), store, textOnlyRuntime{}, compiled, plan); err == nil {
		t.Fatal("a runtime that cannot speak was evaluated")
	}
	// Both suites built before a judge was pinned name the recognizer alone. Such a suite is another plan over the
	// same texts, claims nothing of the recognizer's recipe, and is read under a campaign of its own; a rerun of
	// either leaves its campaign with its first reading.
	unpinned := suite
	unpinned.JudgeRecipe = artifact.ID{}
	open := testcheck.Must(compileSpeechRoundTrip(unpinned))(t)
	if open.identity == compiled.identity || open.dataset != compiled.dataset || open.split != compiled.split {
		t.Fatal("a suite that pins no judge recipe is the pinned suite's plan, or reads other texts than it")
	}
	openPlan := testcheck.Must(bindSpeechRoundTrip(open, authorities))(t)
	publishPlanFixtureAuthorities(t, store, openPlan)
	for _, identity := range []artifact.ID{{}, judge, planID(t, artifact.KindRecipe, "recognizer-a-v2")} {
		other = speaker
		other.identity = identity
		if heard, err := evaluateSpeechRoundTrip(t.Context(), store, other, open, openPlan); err != nil || heard.Errors != report.Errors {
			t.Fatalf("a suite that pins no judge recipe, judged under recipe %s, counts %d errors (%v), want the %d its texts are heard with", identity, heard.Errors, err, report.Errors)
		}
	}
	trips := 0
	campaign, held := fixtureCampaign(t, "speech", fadingSpeaker{echoSpeaker: speaker, clear: len(suite.Cases), trips: &trips})
	first, again := evaluatedTwice(t, campaign, held, campaignSuite(t, campaign, suite))
	if again == first {
		t.Fatal("the rerun that was heard as nothing reports what the first reading did: the campaign's hold tries nothing")
	}
	if other, _ := evaluatedTwice(t, campaign, held, campaignSuite(t, campaign, unpinned)); other == first || other == again {
		t.Fatalf("the suite that pins no judge recipe reports %s, a reading of the pinned suite", other)
	}
}

// TestSpeechRoundTripCountsWordsWrittenOneWay holds a round-trip suite to the
// counting it names. A judge that writes digits for a spelled-out number and
// a contraction in full is charged for each by the plain steps, and for none
// by the recognizers' own normalizer; a suite that names no counting is the
// suite it always was, to its identity, and is counted the plain way; a suite
// built now names the normalizer; and no suite names a step the evaluator
// does not own.
func TestSpeechRoundTripCountsWordsWrittenOneWay(t *testing.T) {
	t.Parallel()
	const (
		said  = "Departing from five hundred thousand throats, three cheers burst forth; it wasn't the goat's."
		heard = "departing from 500000 throats 3 cheers burst forth it was not the goat is"
	)
	score := func(suite SpeechRoundTripSuite) (speechRoundTripPlan, speechRoundTripReport) {
		t.Helper()
		compiled := testcheck.Must(compileSpeechRoundTrip(suite))(t)
		plan := testcheck.Must(bindSpeechRoundTrip(compiled, ExactAuthorities{
			ModelDefinition: planID(t, artifact.KindModelDefinition, "model"), RuntimeRecipe: planID(t, artifact.KindRecipe, "recipe"),
			CodeCommit: planTestCommit, Environment: planEnvironment(t, "environment"),
			Execution: ExecutionPolicy{Lifecycle: LifecycleResident},
		}))(t)
		store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
		defer store.Close()
		publishPlanFixtureAuthorities(t, store, plan)
		report := testcheck.Must(evaluateSpeechRoundTrip(t.Context(), store, echoSpeaker{judge: "recognizer-a", heard: map[string]string{said: heard}}, compiled, plan))(t)
		return compiled, report
	}
	plain := SpeechRoundTripSuite{Kind: speechRoundTripKind, Schema: "fixture/v1", Source: "fixture", Voice: "alba", Seed: 7, Judge: "recognizer-a", Cases: []SpeechRoundTripCase{{Name: "numbers", Text: said}}}
	oneWay := plain
	oneWay.Normalization = slices.Clone(writtenOneWay)
	plainPlan, plainReport := score(plain)
	oneWayPlan, oneWayReport := score(oneWay)
	if plainReport.Errors == 0 {
		t.Fatal("the plain steps charged a judge nothing for writing in its own conventions: the case tries nothing")
	}
	if oneWayReport.Errors != 0 || oneWayReport.Words != uint64(len(strings.Fields(heard))) {
		t.Fatalf("written one way, the judge is charged %d of %d words, and it wrote what was said", oneWayReport.Errors, oneWayReport.Words)
	}
	if plainPlan.identity == oneWayPlan.identity || plainPlan.dataset == oneWayPlan.dataset || oneWayReport.Dataset != oneWayPlan.dataset {
		t.Fatal("a suite counted another way is the suite, or the set, it was made from: its reading could not be told from the plain one")
	}
	named := plain
	named.Normalization = slices.Clone(roundTripNormalization)
	if namedPlan, namedReport := score(named); namedReport.Errors != plainReport.Errors || namedReport.Words != plainReport.Words || namedPlan.dataset != plainPlan.dataset {
		t.Fatalf("a suite that names no counting is charged %d of %d words, and one that names the plain steps %d of %d, over the same set: %v", plainReport.Errors, plainReport.Words, namedReport.Errors, namedReport.Words, namedPlan.dataset == plainPlan.dataset)
	}
	if texts, err := artifact.JSONID(artifact.KindDataset, plain.Cases); err != nil || texts != plainPlan.dataset {
		t.Fatalf("the texts counted the plain way are no longer the set their texts alone identify: %v", err)
	}
	if encoded, err := json.Marshal(plain); err != nil || bytes.Contains(encoded, []byte("normalization")) {
		t.Fatalf("a suite that names no counting is written with one, so a stored suite's identity would move: %s, %v", encoded, err)
	}
	built, err := speechRoundTripSuiteOf([]string{sentence("ONE TEXT OF THE CORPUS READ ALOUD")}, SpeechRoundTripSpec{Parquet: "corpus.parquet", Cases: 1, Voice: "alba", Judge: "granite"})
	if err != nil || !slices.Equal(built.Normalization, writtenOneWay) {
		t.Fatalf("a suite built now is counted by %v, %v", built.Normalization, err)
	}
	unknown := plain
	unknown.Normalization = []TranscriptionNormalization{"as-heard"}
	if _, err := compileSpeechRoundTrip(unknown); err == nil {
		t.Fatal("a suite named a counting the evaluator does not own")
	}
}

// TestSpeechRoundTripRefusesWhatItCannotCompile holds the compiler to a suite
// with no voice, no judge, no words or a repeated case.
func TestSpeechRoundTripRefusesWhatItCannotCompile(t *testing.T) {
	t.Parallel()
	valid := func() SpeechRoundTripSuite {
		return SpeechRoundTripSuite{Kind: speechRoundTripKind, Schema: "fixture/v1", Source: "fixture", Voice: "alba", Judge: "j", Cases: []SpeechRoundTripCase{
			{Name: "a", Text: "One two."}, {Name: "b", Text: "Three four."},
		}}
	}
	if _, err := compileSpeechRoundTrip(valid()); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*SpeechRoundTripSuite){
		"no voice":        func(s *SpeechRoundTripSuite) { s.Voice = "" },
		"no judge":        func(s *SpeechRoundTripSuite) { s.Judge = "" },
		"a text of marks": func(s *SpeechRoundTripSuite) { s.Cases[0].Text = " ... " },
		"a repeated case": func(s *SpeechRoundTripSuite) { s.Cases[1].Name = "a" },
		"no cases":        func(s *SpeechRoundTripSuite) { s.Cases = nil },
	} {
		suite := valid()
		change(&suite)
		if _, err := compileSpeechRoundTrip(suite); err == nil {
			t.Errorf("a suite with %s compiled", name)
		}
	}
}

// TestSpeechRoundTripSuiteIsPickedBySeedFromTheUsableTexts holds the selection
// to its spec: the same seed picks the same texts, another seed others, each
// read as a sentence, and too few texts is refused.
func TestSpeechRoundTripSuiteIsPickedBySeedFromTheUsableTexts(t *testing.T) {
	t.Parallel()
	var texts []string
	for index := range 20 {
		texts = append(texts, sentence(fmt.Sprintf("TEXT NUMBER %d OF THE CORPUS READ ALOUD", index)))
	}
	spec := SpeechRoundTripSpec{Parquet: "corpus.parquet", Cases: 5, Seed: 17, Voice: "alba", SynthesisSeed: 7, Judge: "granite"}
	first := testcheck.Must(speechRoundTripSuiteOf(texts, spec))(t)
	again, _ := speechRoundTripSuiteOf(texts, spec)
	// A pinned judge picks the same texts and is written into the suite; a suite that pins none is written without
	// one, as the suites built before the pin are, so their identities do not move.
	pinned := spec
	pinned.JudgeRecipe = planID(t, artifact.KindRecipe, "granite-v1")
	judged := testcheck.Must(speechRoundTripSuiteOf(texts, pinned))(t)
	plain, named := testcheck.Must(json.Marshal(first))(t), testcheck.Must(json.Marshal(judged))(t)
	if !slices.Equal(caseTexts(first), caseTexts(judged)) || bytes.Contains(plain, []byte("judge_recipe")) || !bytes.Contains(named, []byte(pinned.JudgeRecipe.String())) {
		t.Fatalf("a pinned judge picks other texts, is left out of its suite, or a suite that pins none names one:%s%s%s%s", "\n", plain, "\n", named)
	}
	spec.Seed++
	other, _ := speechRoundTripSuiteOf(texts, spec)
	if len(first.Cases) != 5 || !slices.Equal(caseTexts(first), caseTexts(again)) || slices.Equal(caseTexts(first), caseTexts(other)) {
		t.Fatalf("selection is not a function of the seed: %v / %v / %v", caseTexts(first), caseTexts(again), caseTexts(other))
	}
	if _, err := compileSpeechRoundTrip(first); err != nil {
		t.Fatalf("the suite does not compile: %v", err)
	}
	if got := sentence("HE HOPED THERE WOULD BE STEW"); got != "He hoped there would be stew." {
		t.Fatalf("sentence = %q", got)
	}
	spec.Cases = 21
	if _, err := speechRoundTripSuiteOf(texts, spec); err == nil || !strings.Contains(err.Error(), "fewer than the 21") {
		t.Fatalf("asking for more texts than there are: %v", err)
	}
}

// TestLibriSpeechPicksTheRecordingsOfTheRoundTripsTexts: for one count and seed, the recordings a LibriSpeech suite
// picks are the recordings of the texts the round-trip suite reads aloud, in its order, each at its own row; another
// seed picks others; a suite of them is counted as the round trip is; too few usable recordings are refused; and a
// transcript is usable between six and twenty-five words.
func TestLibriSpeechPicksTheRecordingsOfTheRoundTripsTexts(t *testing.T) {
	t.Parallel()
	// The rows seed 17 picks first, second and last of sixteen among forty recordings three rows apart.
	const pinnedFirst, pinnedSecond, pinnedLast = 18, 105, 93
	var usable []LibriSpeechPick
	var texts []string
	for index := range 40 {
		recording := LibriSpeechPick{Row: uint64(3 * index), Text: fmt.Sprintf("RECORDING NUMBER %d OF THE CORPUS AS SPOKEN", index)}
		usable, texts = append(usable, recording), append(texts, sentence(recording.Text))
	}
	for _, picked := range []struct {
		cases int
		seed  uint64
	}{{1, 17}, {16, 17}, {16, 18}, {40, 3}} {
		spec := SpeechRoundTripSpec{Parquet: "corpus.parquet", Cases: picked.cases, Seed: picked.seed}
		recordings := testcheck.Must(pickedBySeed(usable, spec.Parquet, spec.Cases, spec.Seed))(t)
		read := caseTexts(testcheck.Must(speechRoundTripSuiteOf(texts, spec))(t))
		rows := map[uint64]bool{}
		for index, recording := range recordings {
			if index >= len(read) || sentence(recording.Text) != read[index] || !slices.Contains(usable, recording) || rows[recording.Row] {
				t.Fatalf("%d cases by seed %d: recording %d is %+v, want the recording of the round trip's text %d, %q, at a row of its own", picked.cases, picked.seed, index, recording, index, read)
			}
			rows[recording.Row] = true
		}
		if len(recordings) != picked.cases || len(read) != picked.cases {
			t.Fatalf("%d cases by seed %d: %d recordings and %d texts", picked.cases, picked.seed, len(recordings), len(read))
		}
	}
	first, other := testcheck.Must(pickedBySeed(usable, "corpus.parquet", 16, 17))(t), testcheck.Must(pickedBySeed(usable, "corpus.parquet", 16, 18))(t)
	if slices.Equal(first, other) || usable[0].Row != 0 || usable[39].Row != 117 {
		t.Errorf("seeds 17 and 18 pick the same recordings, or picking moved the recordings it was given: %v", first)
	}
	// How a seed picks is pinned: another shuffle would move every suite already built and scored.
	if rows := []uint64{first[0].Row, first[1].Row, first[15].Row}; !slices.Equal(rows, []uint64{pinnedFirst, pinnedSecond, pinnedLast}) {
		t.Errorf("seed 17 picks rows %v first, second and last of 16, want %d, %d and %d", rows, pinnedFirst, pinnedSecond, pinnedLast)
	}
	if _, err := pickedBySeed(usable, "corpus.parquet", 41, 17); err == nil || !strings.Contains(err.Error(), "fewer than the 41") {
		t.Errorf("asking for more recordings than are usable: %v", err)
	}
	if _, err := PickLibriSpeech(t.Context(), "corpus.parquet", 0, 17); err == nil {
		t.Error("a pick of no recording is taken")
	}
	counted := LibriSpeechNormalization()
	suite := testcheck.Must(speechRoundTripSuiteOf(texts, SpeechRoundTripSpec{Parquet: "corpus.parquet", Cases: 1, Seed: 17}))(t)
	if !slices.Equal(counted, suite.Normalization) || len(counted) == 0 {
		t.Errorf("a suite of recordings is counted by %v and the round trip by %v, want one way", counted, suite.Normalization)
	}
	counted[0] = TranscriptionLowercase
	if slices.Equal(LibriSpeechNormalization(), counted) {
		t.Error("changing the normalization a caller was given changed the one the next is given")
	}
	for words, want := range map[int]bool{5: false, 6: true, 25: true, 26: false} {
		if got := usableTranscript(strings.Repeat("WORD ", words)); got != want {
			t.Errorf("a transcript of %d words is usable: %t, want %t", words, got, want)
		}
	}
}

func caseTexts(suite SpeechRoundTripSuite) []string {
	var texts []string
	for _, testCase := range suite.Cases {
		texts = append(texts, testCase.Text)
	}
	return texts
}
