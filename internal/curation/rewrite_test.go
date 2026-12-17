package curation

import (
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// TestRewriteUnitsMatchPinnedM4 starts from the stage's cleaned messages
// and accepted table. M4 adds two note sources and a phrase override to
// M3, so its work set must be checked against that specific input.
func TestRewriteUnitsMatchPinnedM4(t *testing.T) {
	run := stageRun(t, referenceStageVectorsAndEntries(t), nil)
	_, work := pinnedRewriteUnits(t, run)
	units := work.units
	want := loadReferencePin(t).Inventory.Files["fixtures/golden/m4/dump/rewrite_unit.jsonl"]
	got := testcheck.Must(units.digest())(t)
	if got != want || len(units) != 1103 {
		t.Errorf("rewrite units %s, want %s", got, want)
	}
}

func pinnedRewriteUnits(t *testing.T, run *nearRun) (*phraseTable, *rewriteWork) {
	t.Helper()
	table := phraseTable{entries: map[string]*phraseEntry{}}
	for _, change := range pinnedStageEntry(t, "testdata/combine_sharegpt_phrase_accept.jsonl.gz", "018-phrase-accept.jsonl.gz") {
		if change.Op != "+" || (change.Table != "phrase_table" && change.Table != "meta") {
			continue
		}
		var row struct {
			Accepted      int
			Phrase, Split string
			Key, Value    string
		}
		testcheck.NoError(t, json.Unmarshal(change.Row, &row))
		if change.Table == "meta" && row.Key == "phrase_table_version" {
			table.Version = row.Value
		} else if row.Accepted == 1 {
			table.entries[row.Phrase] = &phraseEntry{split: row.Split}
			table.matcher.add(row.Phrase)
			table.accepted = append(table.accepted, [2]string{row.Phrase, row.Split})
		}
	}
	work := newRewriteWork(true)
	var hits int
	for _, id := range run.keptIDs() {
		hits += table.score(run.conversations[id], work).densities[phraseReward].hits
	}
	t.Logf("%d reward hits, %d distinct units", hits, len(work.units))
	return &table, work
}

type rewriteRecording struct {
	validity, attempts []entryRow
	related            relatedResult
}

func pinnedReplay(t *testing.T) (*nearRun, *phraseTable, *rewriteWork, rewriteRecording) {
	t.Helper()
	// Stage 021 reuses calls made during 020. Supply only model_call
	// rows. The comparison reads a separate hash of the final M4 dump.
	validity := pinnedStageEntry(t, "testdata/combine_sharegpt_020-deslop-validity.jsonl.gz", "020-deslop-validity.jsonl.gz")
	attempts := pinnedStageEntry(t, "testdata/combine_sharegpt_021-deslop-rewrite.jsonl.gz", "021-deslop-rewrite.jsonl.gz")
	run := stageRun(t, referenceStageVectorsAndEntries(t), slices.Concat(validity, attempts))
	table, work := pinnedRewriteUnits(t, run)
	// Refit the null threshold and the topic neighbourhoods from the
	// stage population. Its override changes the accepted set only.
	near, expected := stageNearRun(t)
	cfg, thresholds := nearSpecSettings(t)
	stages := runNearStages(t, near, expected, thresholds, cfg, referenceRelatedSettings)
	fit := testcheck.Must(run.phraseTable(t.Context(), run.keptIDs(), stages.clustering.representative, run.conversationVectors()))(t)
	table.topics, table.Threshold, table.Reference = fit.topics, fit.Threshold, fit.Reference
	table.RewriteDigest = testcheck.Must(work.units.digest())(t)
	for text, entry := range fit.entries {
		if table.entries[text] == nil && entry.reason != "" {
			table.entries[text] = entry
		}
	}
	run.rewriter, run.scorer = "stub-rewriter", "stub-scorer"
	return run, table, work, rewriteRecording{validity, attempts, stages.related}
}

func TestRewriteAttemptsMatchPinnedM4(t *testing.T) {
	run, table, work, recording := pinnedReplay(t)
	validity, attempts := recording.validity, recording.attempts
	got := testcheck.Must(run.replayRewrites(t.Context(), table, work, run.keptIDs(), rewriteRoundLimit))(t)
	files := loadReferencePin(t).Inventory.Files
	cal := got.Calibration
	if cal.Units != 60 || cal.Judged != 24 || !cal.Scorer || cal.Preserving != 180 || cal.Disfluent != 120 {
		t.Errorf("unexpected M4 calibration %+v", cal)
	}
	meta := []string{
		dumpRow(map[string]any{"key": "deslop-validity.meaning-refused", "value": cal.MeaningRefused}),
		dumpRow(map[string]any{"key": "deslop-validity.fluency-refused", "value": cal.FluencyRefused}),
		dumpRow(map[string]any{"key": "deslop_fluency", "value": "measured"}),
	}
	slices.Sort(meta)
	sameRows(t, "rewrite calibration", meta, tableRows(t, validity, "meta"))
	limits := map[string]string{"deslop-rewrite.meaning": got.Settings.Meaning, "deslop-rewrite.fluency_margin": got.Settings.FluencyMargin}
	for _, change := range validity {
		if change.Op != "+" || change.Table != "threshold" {
			continue
		}
		var row struct{ Name, Status, Value string }
		testcheck.NoError(t, json.Unmarshal(change.Row, &row))
		if row.Status != "uncalibrated" || limits[row.Name] != row.Value {
			t.Errorf("M4 settings disagree with stage 020 %+v", row)
		}
		delete(limits, row.Name)
	}
	if len(limits) != 0 {
		t.Errorf("missing M4 threshold evidence %v", limits)
	}
	t.Logf("replayed %+v using %d calls", got, len(run.calls.asked))
	if !got.Settled || !slices.Equal(got.Rounds, []rewriteRound{{1103, 1, 0, table.Version}, {Version: table.Version}}) {
		t.Errorf("rejected proposal should settle without another call: %+v", got.Rounds)
	}
	if got.Attempts != 3146 || got.Accepted != 95 || got.Exhausted != 1008 ||
		got.Edits != 95 || got.Messages != 95 || got.ExhaustedTurns != 410 || got.FullyRewritten != 24 ||
		got.Candidates != 1 || got.AcceptedPhrases != 0 {
		t.Errorf("unexpected M4 counts %+v", got)
	}
	for name, digest := range map[string]string{
		"rewrite_unit": got.UnitDigest, "meta": got.MetaDigest,
		"rewrite_attempt": got.Digest, "deslop_edit": got.EditDigest,
		"deslop_message": got.MessageDigest, "conversation_flag": got.FlagDigest,
		"rewriter_candidate": got.CandidateDigest, "phrase_table": got.DecisionDigest,
	} {
		if want := files["fixtures/golden/m4/dump/"+name+".jsonl"]; digest != want {
			t.Errorf("%s digest %s, want %s", name, digest, want)
		}
	}
	if want := recordedKeys(t, slices.Concat(validity, attempts)); !slices.Equal(run.calls.askedSince(nil), want) {
		t.Fatalf("replayed %d distinct calls, expected both stages' %d", len(run.calls.asked), len(want))
	}
	clear(run.calls.responses)
	if _, err := run.replayRewrites(t.Context(), table, work, run.keptIDs(), rewriteRoundLimit); !errors.Is(err, errUnrecordedCall) {
		t.Errorf("missing recording: %v", err)
	}
}

// Change only topic proximity on M4 to exercise the accepting branch in
// tests/deslop/test_audit_staleness.py. The pinned recording itself rejects
// the proposal. Supply explicit empty replies only to newly bound requests.
func TestRewriteReplayMatchesM4AttemptsVariantsAndStops(t *testing.T) {
	run, table, work, _ := pinnedReplay(t)
	ids := run.keptIDs()
	table.topics.nearest = make([][]int, len(table.topics.clusters))
	clear(table.topics.nulls)
	original := table.Version
	first := testcheck.Must(run.replayRewrites(t.Context(), table, work, ids, 1))(t)
	if first.Settled || !slices.Equal(first.Rounds, []rewriteRound{{1103, 1, 1, original}}) || first.Edits != 95 {
		t.Fatalf("one round must stop with a pending proposal: %+v", first)
	}
	initial := maps.Clone(run.calls.asked)
	const inserted = "to put it plainly"
	if _, err := run.replayRewrites(t.Context(), table, work, ids, rewriteRoundLimit); !errors.Is(err, errUnrecordedCall) || table.Version != original || table.entries[inserted] != nil {
		t.Fatalf("missing retry calls must leave the fit unchanged, got %v", err)
	}

	// Only the 33 outputs holding this insertion should be redone. Each
	// must explicitly name the new phrase, use its own context and keep
	// its seed. All three failures leave the original turn intact.
	for u, avoid := range work.units {
		phrases := append(slices.Collect(maps.Keys(avoid)), inserted)
		slices.Sort(phrases)
		before := u.context
		if before == "" {
			before = "(none)"
		}
		prompt := strings.NewReplacer("{phrases}", `"`+strings.Join(phrases, `"; "`)+`"`, "{context}", before, "{sentence}", u.sentence).Replace(rewriteTemplate)
		a, b, err := u.hashes()
		testcheck.NoError(t, err)
		for i := range referenceRewrite.MaxAttempts {
			seed := artifact.HashUniform("deslop-seed", a+":"+b+":"+strconv.Itoa(i)) % (1 << 31)
			key := testcheck.Must(canonicalDigest(map[string]any{
				"path": completionsPath, "model": run.rewriter, "request": map[string]any{
					"messages": []any{map[string]any{"role": "user", "content": prompt}},
					"seed":     seed, "temperature": json.Number("0.7"), "max_tokens": 2*len(strings.Fields(u.sentence)) + 32,
				},
			}))(t)
			run.calls.responses[key] = `{"choices":[]}`
		}
	}
	clear(run.calls.asked)
	got := testcheck.Must(run.replayRewrites(t.Context(), table, work, ids, rewriteRoundLimit))(t)
	if !got.Settled || table.Version == original || !slices.Equal(got.Rounds, []rewriteRound{{1103, 1, 1, original}, {33, 0, 0, table.Version}}) ||
		got.Accepted != 62 || got.Edits != 62 || got.Exhausted != 1041 || got.Failures["completion:no-choice"] != 99 ||
		got.CandidateDigest != first.CandidateDigest || got.DecisionDigest != first.DecisionDigest || got.MetaDigest != first.MetaDigest ||
		got.UnitDigest == first.UnitDigest || got.EditDigest == first.EditDigest || got.MessageDigest == first.MessageDigest {
		t.Fatalf("stale attempts survived or the original evidence changed: %+v", got)
	}
	if len(run.calls.asked) != len(initial)+99 {
		t.Fatalf("expected exactly 99 new requests, got %d", len(run.calls.asked)-len(initial))
	}
	for key, n := range initial {
		if run.calls.asked[key] != n {
			t.Fatalf("initial request %s asked %d instead of %d times", key, run.calls.asked[key], n)
		}
	}
	for _, turn := range work.turns {
		if run.conversations[turn.id].turns[turn.index].text != turn.text {
			t.Fatalf("cleaned input changed in %s", turn.id)
		}
	}
}

func TestRewriteCalibrationWithdrawsUnsupportedLimits(t *testing.T) {
	validity := pinnedStageEntry(t, "testdata/combine_sharegpt_020-deslop-validity.jsonl.gz", "020-deslop-validity.jsonl.gz")
	run := stageRun(t, referenceStageVectorsAndEntries(t), validity)
	run.rewriter = "stub-rewriter"
	table, work := pinnedRewriteUnits(t, run)
	var report RewriteEvidence
	report.Settings.Meaning, report.Settings.FluencyMargin = "0.99", "0.1"
	first := testcheck.Must(run.calibrateRewrites(t.Context(), table, work.units, &report))(t)
	if len(first) != 60 || report.Settings != referenceRewrite || report.Calibration.MeaningRefused == "" || report.Calibration.Scorer || report.Calibration.FluencyRefused != "no fluency_scorer role: the condition is unmeasured" {
		t.Fatalf("retained unsupported calibration %+v", report)
	}
	run.scorer = "stub-scorer"
	clear(run.calls.asked)
	testcheck.Must(run.calibrateRewrites(t.Context(), table, work.units, &report))(t)
	if want := recordedKeys(t, validity); !slices.Equal(run.calls.askedSince(nil), want) {
		t.Fatalf("calibration asked %d distinct calls, want exactly %d", len(run.calls.asked), len(want))
	}
	if report.Settings != referenceRewrite || !report.Calibration.Scorer || report.Calibration.FluencyRefused == "" {
		t.Fatalf("missing calibration refusal %+v", report)
	}
	for _, tc := range []struct {
		positive, negative []float64
		want               string
	}{
		{[]float64{0, -0.25}, []float64{-0.5, -1}, "0.250000"},
		{[]float64{0, -1}, []float64{-1, -2}, "0"},
		{[]float64{0, -1}, []float64{0, -1}, ""},
		{nil, []float64{-1}, ""},
	} {
		value, reason := fluencyMargin(tc.positive, tc.negative, "0.5")
		if value != tc.want || (value == "") != (reason != "") {
			t.Errorf("%+v got %q (%s)", tc, value, reason)
		}
	}
}

func TestRewriteUnitsKeepContextInsideTheTurn(t *testing.T) {
	table := phraseTable{entries: map[string]*phraseEntry{"say this": {split: phraseReward}, "say * now": {split: phraseReward}, "this now": {split: phraseHeldOut}}}
	for p := range table.entries {
		table.matcher.add(p)
	}
	const text = "Say this now."
	work := newRewriteWork(false)
	for _, turn := range []nearTurn{
		{role: dataset.RoleUser, kind: dataset.TurnText, text: "Ignore. " + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "This now."},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Before.\n```\nSay this now.\n```\n" + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Before. " + text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: text},
	} {
		table.score(nearConversation{turns: []nearTurn{turn}}, work)
	}
	units := work.units
	for _, prev := range []string{"", "Before."} {
		if len(units) != 2 || !maps.Equal(units[rewriteUnit{text, prev}], map[string]bool{"say this": true, "say * now": true}) {
			t.Fatalf("unexpected units %+v", units)
		}
	}
}

func TestRewriteAssemblyKeepsUnicodeGapsAndOffsets(t *testing.T) {
	table := phraseTable{entries: map[string]*phraseEntry{"say this": {split: phraseReward}}}
	table.matcher.add("say this")
	const text = "  Say this café.\t Say this again.\n\nSay this 最後.  "
	work := newRewriteWork(true)
	table.score(nearConversation{id: "c", turns: []nearTurn{
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: text},
		{role: dataset.RoleAssistant, kind: dataset.TurnText, text: "Untouched."},
	}}, work)
	if len(work.turns) != 1 || len(work.turns[0].spans) != 3 || work.totals["c"] != 4 {
		t.Fatalf("wrong sentence boundaries %+v", work)
	}
	turn := work.turns[0]
	outcomes := map[rewriteUnit]rewriteOutcome{
		turn.spans[0].unit: {output: "Café."},
		turn.spans[1].unit: {sentence: "unchanged", attempt: -1},
		turn.spans[2].unit: {output: "最後です。", attempt: 2},
	}
	value, edits, stuck, err := turn.assemble("table", outcomes)
	testcheck.NoError(t, err)
	if value != "  Café.\t Say this again.\n\n最後です。  " || len(edits) != 2 || !slices.Equal(stuck, []string{"unchanged"}) {
		t.Fatalf("assembled %q with %v and %v", value, edits, stuck)
	}
	for _, line := range edits {
		var edit struct {
			Start, End            int
			NewStart              int `json:"new_start"`
			NewEnd                int `json:"new_end"`
			Original, Replacement string
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &edit))
		if string([]rune(text)[edit.Start:edit.End]) != edit.Original || string([]rune(value)[edit.NewStart:edit.NewEnd]) != edit.Replacement {
			t.Errorf("incorrect offsets in %s", line)
		}
	}
	report := RewriteEvidence{Settings: referenceRewrite}
	testcheck.NoError(t, work.assemble(t.Context(), "table", outcomes, &report, nil))
	if report.FullyRewritten != 0 || report.Edits != 2 || report.Messages != 1 || report.ExhaustedTurns != 1 {
		t.Fatalf("exactly half the sentences changed %+v", report)
	}
}

func TestRewriteFluencyRejectsInvalidScores(t *testing.T) {
	run := nearRun{scorer: "scorer", calls: &nearCalls{responses: map[string]string{}, asked: map[string]int{}}}
	key := testcheck.Must(canonicalDigest(map[string]any{"model": "scorer", "path": "/v1/completions",
		"request": map[string]any{"prompt": "a b", "max_tokens": 0, "echo": true, "logprobs": 1}}))(t)
	for _, values := range []string{"[-1]", "[null,-1]", "[1,-1]", "[-1,true]"} {
		run.calls.responses[key] = `{"choices":[{"logprobs":{"tokens":["a","b"],"token_logprobs":` + values + `}}]}`
		if _, _, err := run.fluency("a b", 1); err == nil || errors.Is(err, errUnrecordedCall) {
			t.Errorf("malformed scores %s yielded %v", values, err)
		}
	}
}

func TestRewriteAuditSeparatesInsertionsFromCopiedWords(t *testing.T) {
	for _, tc := range []struct {
		source, result string
		want           []string
	}{
		{"It crossed the old bridge.", "To put it plainly the old bridge.", []string{"to put", "put it", "it plainly", "to put it", "put it plainly", "to put it plainly"}},
		{"Old name.", "A phrase `kept` stays here. New sentence.", []string{"a phrase", "stays here", "new sentence"}},
		{"Alpha beta gamma delta.", "Alpha beta added words gamma delta.", []string{"added words"}},
		{"One two.", "One two one two.", []string{"one two"}},
		{"Café noir.", "Cafe\u0301 noir.", nil},
	} {
		got := insertedPhrases(tc.source, tc.result)
		slices.Sort(tc.want)
		if !slices.Equal(slices.Sorted(maps.Keys(got)), tc.want) {
			t.Errorf("%q to %q got %v, want %v", tc.source, tc.result, got, tc.want)
		}
	}
	// Neither repeated source text nor a repeated target can displace
	// the first equal-length match chosen by the reference.
	if anchors := insertionAnchors([]string{"a", "b", "c", "d"}, []string{"c", "d", "a", "b", "a", "b"}); !slices.Equal(anchors, []bool{false, false, true, true, false, false}) {
		t.Errorf("tied anchors %v", anchors)
	}
}
