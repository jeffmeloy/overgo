package evaluation

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

// TestBoundModelReplayRefusesMissingOrMismatchedRecordings imports one recorded call of every modeled operation in
// the pinned slice (each stage entry's model and path) and replays each offline through a reader alone, with no model
// and no client, to the response the reference recorded. A call with no recording, the same request asked of another
// model, a recorded row whose request no longer matches its key, and a record filed under a call it does not name are
// each missing or refused evidence, and nothing can ask a model for them.
func TestBoundModelReplayRefusesMissingOrMismatchedRecordings(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	// The pinned slice's stage entries that record model calls, by the pin's inventory digest
	// (fixtures/qualification_pin.json at 476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149), and every model and path each
	// records: the fixture holds the smallest recorded row of each.
	entries := map[string]string{
		"fixtures/golden/stages/entries/007-near-calibrate.jsonl.gz":    "fee5c5edb0decedfad4b66b56f7e0ec7b554dc190dc33380e521bbfc827bae0d",
		"fixtures/golden/stages/entries/009-related-groups.jsonl.gz":    "6de902ae1034a6bf646484ca21139597b258c3e0a1830c277fa34e549b044fdc",
		"fixtures/golden/stages/entries/020-deslop-validity.jsonl.gz":   "38b376782401ba281cd364b3ef35ea81d2174ce1249dbd6b7abe60b843d8a622",
		"fixtures/golden/stages/entries/021-deslop-rewrite.jsonl.gz":    "71c2b8c57483d4dcf70a629d172df011abd8646f12d4267aaa12e35a1779b7ff",
		"fixtures/golden/stages/entries/025-system-leakage.jsonl.gz":    "98d95e147eb7410345a23e5a9473d4288138f34d3e8f584c5438566480972919",
		"fixtures/golden/stages/entries/026-system-prompt.jsonl.gz":     "523af82c2cee447fb40b3c3cc3f5dacfa94ba5073820bbfa2fc1fe67943d3621",
		"fixtures/golden/stages/entries/027-token-counts.jsonl.gz":      "f9d0c3289a616a356625a50643f8a2601f379ac450e5bf264b295381e2b00b9c",
		"fixtures/golden/stages/entries/031-retrieval-measure.jsonl.gz": "1f202c601b04472f82c7f4d099aa584607cda47a6d348741639df795837e94f2",
	}
	operations := []string{
		"007-near-calibrate stub-judge /v1/chat/completions", "007-near-calibrate stub-model /v1/embeddings",
		"009-related-groups stub-model /v1/embeddings",
		"020-deslop-validity stub-judge /v1/chat/completions", "020-deslop-validity stub-model /v1/embeddings",
		"020-deslop-validity stub-rewriter /v1/chat/completions", "020-deslop-validity stub-scorer /v1/completions",
		"021-deslop-rewrite stub-model /v1/embeddings", "021-deslop-rewrite stub-rewriter /v1/chat/completions",
		"021-deslop-rewrite stub-scorer /v1/completions",
		"025-system-leakage stub-judge /v1/chat/completions", "025-system-leakage stub-rewriter /v1/chat/completions",
		"026-system-prompt stub-rewriter /v1/chat/completions",
		"027-token-counts stub-tokenizer /tokenize",
		"031-retrieval-measure stub-model /v1/embeddings",
	}
	// The one role of the pinned configuration that records no call in the slice: media vectors are caches, not calls.
	unrecordedRoles := []string{"audio_embedder"}

	data := testcheck.Must(os.ReadFile("testdata/combine_sharegpt_calls.jsonl"))(t)
	var rows []recordedCall
	var seen []string
	recordedRoles := map[string]bool{}
	scanner := bufio.NewScanner(bytes.NewReader(data))
	scanner.Buffer(nil, len(data))
	for scanner.Scan() {
		var line struct {
			Entry string       `json:"entry"`
			Line  int          `json:"line"`
			Row   recordedCall `json:"row"`
		}
		testcheck.NoError(t, json.Unmarshal(scanner.Bytes(), &line))
		if _, pinned := entries[line.Entry]; !pinned || line.Line < 1 {
			t.Fatalf("%s line %d is not a line of a pinned stage entry", line.Entry, line.Line)
		}
		stage := strings.TrimSuffix(strings.TrimPrefix(line.Entry, "fixtures/golden/stages/entries/"), ".jsonl.gz")
		seen = append(seen, fmt.Sprintf("%s %s %s", stage, line.Row.Model, line.Row.Path))
		for role, model := range referenceRoleModels {
			if model == line.Row.Model {
				recordedRoles[role] = true
			}
		}
		rows = append(rows, line.Row)
	}
	testcheck.NoError(t, scanner.Err())
	slices.Sort(seen)
	if !slices.Equal(seen, operations) {
		t.Fatalf("the fixture's calls are %q, want one of each modeled operation %q", seen, operations)
	}
	for role := range referenceRoleModels {
		if recordedRoles[role] == slices.Contains(unrecordedRoles, role) {
			t.Errorf("role %s: recorded %v in the slice, contrary to its declaration", role, recordedRoles[role])
		}
	}

	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	t.Cleanup(func() { testcheck.NoError(t, store.Close()) })
	// Offline replay reads through this alone: no writer, no model, no client.
	reader := struct{ artifact.Reader }{store}
	calls := make([]modelCall, len(rows))
	for index, row := range rows {
		calls[index] = testcheck.Must(importRecordedCall(ctx, store, row))(t)
	}
	for index, call := range calls {
		response := testcheck.Must(replayCall(ctx, reader, call))(t)
		if response != rows[index].Response {
			t.Errorf("%s %s %s replayed %q, want the recorded %q", call.Model, call.Path, rows[index].Key, response, rows[index].Response)
		}
	}

	// A call no stage recorded is missing evidence.
	missing := modelCall{Model: "stub-tokenizer", Path: "/tokenize", Request: `{"prompt":"a text no stage rendered"}`}
	if _, err := replayCall(ctx, reader, missing); !errors.Is(err, errUnrecorded) {
		t.Errorf("an unrecorded call replayed with %v, want missing evidence", err)
	}
	// The same request asked of another model is not answered by the first model's recording.
	judged := calls[slices.IndexFunc(calls, func(call modelCall) bool { return call.Model == "stub-judge" })]
	asRewriter := judged
	asRewriter.Model = "stub-rewriter"
	if _, err := replayCall(ctx, reader, asRewriter); !errors.Is(err, errUnrecorded) {
		t.Errorf("the judge's recording answered the rewriter: %v", err)
	}
	// A model no role of the pinned configuration names has no definition to replay under.
	unnamed := judged
	unnamed.Model = "stub-unconfigured"
	if _, err := replayCall(ctx, reader, unnamed); err == nil {
		t.Error("a model no role names replayed a recording")
	}
	// A recorded row whose request no longer matches its key is refused at import, and its call stays unrecorded.
	altered := rows[0]
	altered.Request = strings.TrimSuffix(altered.Request, "}") + `,"user":"another"}`
	if _, err := importRecordedCall(ctx, store, altered); !errors.Is(err, errCallKeyMismatch) {
		t.Errorf("a row whose request does not match its key was imported: %v", err)
	}
	alteredCall := modelCall{Model: altered.Model, Path: altered.Path, Request: altered.Request}
	if _, err := replayCall(ctx, reader, alteredCall); !errors.Is(err, errUnrecorded) {
		t.Errorf("the altered call replayed with %v, want missing evidence", err)
	}
	// A record filed under a call that names another call is refused, not replayed as that call's answer.
	filedUnder := testcheck.Must(missing.asked())(t)
	other := testcheck.Must(calls[0].asked())(t)
	record := testcheck.Must(caseAnswersCodec().NewInitial(caseAnswers{Observed: other, Cases: []json.RawMessage{json.RawMessage(`"{}"`)}}))(t)
	batch := testcheck.Must(caseAnswersCodec().Batch(observedKey+filedUnder.String()+"/0", record, artifact.DependencyLineage(record.ID, filedUnder), nil))(t)
	batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: filedUnder})
	testcheck.Must(artifact.Publish(ctx, store, batch))(t)
	if _, err := replayCall(ctx, reader, missing); err == nil || errors.Is(err, errUnrecorded) {
		t.Errorf("a record of another call filed under this one replayed with %v, want it refused", err)
	}
}
