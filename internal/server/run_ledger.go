package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
)

const (
	// maxRequestIDLength bounds the id a client numbers a submission with.
	maxRequestIDLength = 64

	// submissionAliasRoot binds each numbered submission key atomically to its
	// immutable submissionRecord evidence artifact in OvergoDB (SQA-571).
	submissionAliasRoot = "workflow/submission/"

	// submissionDoneAliasRoot records that a bound numbered submission finished
	// execution cleanly so a retry after a server restart finds the same
	// operation without starting a second execution (SQA-571).
	submissionDoneAliasRoot = "workflow/submission-done/"
)

// submissionRecordContract is the immutable OvergoDB contract for durable
// numbered workflow submissions (SQA-571).
var submissionRecordContract = artifact.JSONContract(artifact.KindEvidence, "overgo.workflow-submission.v1")

// submissionRecord binds a client's request number and submission fingerprint
// to a deterministic content-addressed operation identity in OvergoDB, and
// optionally records its durable completion (Run, Outputs) once finished.
type submissionRecord struct {
	Key         string        `json:"key"`
	Fingerprint string        `json:"fingerprint"`
	Task        recipe.Task   `json:"task"`
	Recipe      artifact.ID   `json:"recipe"`
	Run         *artifact.ID  `json:"run,omitempty"`
	Outputs     []artifact.ID `json:"outputs,omitempty"`
}

// errRequestIDReused refuses a request id the server already holds for a
// different submission.
var errRequestIDReused = errors.New("server: the request id belongs to another submission")

// errSubmissionAbandoned is what the callers waiting on a numbered submission
// are told when its owner never finished it, because submitting panicked.
var errSubmissionAbandoned = errors.New("server: the submission did not complete")

// runLedger coalesces concurrent in-flight attempts for the same numbered
// submission key while the owner binds and starts the durable operation record
// in OvergoDB. Finished submissions live durably in OvergoDB rather than in a
// bounded in-memory eviction table (SQA-571).
type runLedger struct {
	mu      sync.Mutex
	entries map[string]*ledgerEntry
}

// ledgerEntry coordinates concurrent callers racing on one in-flight numbered
// submission until its owner finishes binding and starting the operation.
type ledgerEntry struct {
	fingerprint [sha256.Size]byte
	done        chan struct{}
	operation   artifact.ID
	err         error
}

// validRequestID reports whether id is a token a client may number a submission
// with: letters, digits, hyphen and underscore, at most maxRequestIDLength.
func validRequestID(id string) bool {
	if id == "" || len(id) > maxRequestIDLength {
		return false
	}
	for _, character := range id {
		if !(character >= 'a' && character <= 'z' || character >= 'A' && character <= 'Z' || character >= '0' && character <= '9' || character == '-' || character == '_') {
			return false
		}
	}
	return true
}

// submissionFingerprint identifies what a submission asks for, apart from the id
// it is numbered with.
func submissionFingerprint(body workflowRequest) ([sha256.Size]byte, error) {
	body.Request = ""
	var compact bytes.Buffer
	if err := json.Compact(&compact, body.Input); err == nil {
		body.Input = compact.Bytes()
	}
	encoded, err := json.Marshal(body)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	return sha256.Sum256(encoded), nil
}

// begin claims the in-flight slot for a submission with the fingerprint. The
// caller that finds no in-flight entry owns binding/starting the durable record;
// concurrent callers for the same fingerprint wait on it, and a conflicting
// fingerprint is refused immediately.
func (ledger *runLedger) begin(key string, fingerprint [sha256.Size]byte) (entry *ledgerEntry, owner bool, err error) {
	ledger.mu.Lock()
	defer ledger.mu.Unlock()
	if ledger.entries == nil {
		ledger.entries = map[string]*ledgerEntry{}
	}
	if held, found := ledger.entries[key]; found {
		if held.fingerprint != fingerprint {
			return nil, false, errRequestIDReused
		}
		return held, false, nil
	}
	entry = &ledgerEntry{fingerprint: fingerprint, done: make(chan struct{})}
	ledger.entries[key] = entry
	return entry, true, nil
}

// finish records the in-flight outcome, clears the in-flight slot (durable
// state now lives in OvergoDB), and wakes every waiting caller.
func (ledger *runLedger) finish(key string, entry *ledgerEntry, operation artifact.ID, err error) {
	entry.operation, entry.err = operation, err
	ledger.mu.Lock()
	if ledger.entries[key] == entry {
		delete(ledger.entries, key)
	}
	ledger.mu.Unlock()
	close(entry.done)
}

// run submits as the owner of entry and finishes it however submit returns: a
// panic finishes it as abandoned before it goes on, so callers waiting on the
// submission are released and a retry owns a submission of its own.
func (ledger *runLedger) run(key string, entry *ledgerEntry, submit func() (artifact.ID, error)) (artifact.ID, error) {
	finished := false
	defer func() {
		if !finished {
			ledger.finish(key, entry, artifact.ID{}, errSubmissionAbandoned)
		}
	}()
	operation, err := submit()
	finished = true
	ledger.finish(key, entry, operation, err)
	return operation, err
}

// wait is the operation a numbered submission started, once it has.
func (entry *ledgerEntry) wait(ctx context.Context) (artifact.ID, error) {
	select {
	case <-entry.done:
		return entry.operation, entry.err
	case <-ctx.Done():
		return artifact.ID{}, context.Cause(ctx)
	}
}

// resolveDurableSubmission looks up an already-bound numbered submission in
// store and verifies its fingerprint. When found, completed reports whether a
// durable completion record already exists for the submission, with completion
// carrying its Run and Outputs.
func resolveDurableSubmission(
	ctx context.Context,
	store *overgodb.Store,
	key string,
	fingerprint [sha256.Size]byte,
) (opID artifact.ID, found, completed bool, completion operation.Completion, err error) {
	if store == nil {
		return artifact.ID{}, false, false, operation.Completion{}, errors.New("workflow workspace: durable repository required")
	}
	if err := store.Refresh(ctx); err != nil {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	boundID, exists, err := store.ResolveAlias(ctx, submissionAliasRoot+key)
	if err != nil || !exists {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	record, err := readSubmissionRecord(ctx, store, boundID)
	if err != nil {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	if record.Fingerprint != hex.EncodeToString(fingerprint[:]) {
		return artifact.ID{}, true, false, operation.Completion{}, errRequestIDReused
	}
	doneID, done, err := store.ResolveAlias(ctx, submissionDoneAliasRoot+key)
	if err != nil {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	if done {
		doneRecord, readErr := readSubmissionRecord(ctx, store, doneID)
		if readErr != nil {
			return artifact.ID{}, false, false, operation.Completion{}, readErr
		}
		if doneRecord.Run != nil {
			completion.Run = *doneRecord.Run
		}
		completion.Outputs = doneRecord.Outputs
	}
	return boundID, true, done, completion, nil
}

func readSubmissionRecord(ctx context.Context, store *overgodb.Store, id artifact.ID) (submissionRecord, error) {
	content, ok, err := artifact.ReadContent(ctx, store, id)
	if err != nil {
		return submissionRecord{}, err
	}
	if !ok {
		return submissionRecord{}, fmt.Errorf("server: bound submission %s is missing from store", id)
	}
	if content.Descriptor.Schema != submissionRecordContract.Schema {
		return submissionRecord{}, fmt.Errorf("server: bound submission %s has schema %q", id, content.Descriptor.Schema)
	}
	var record submissionRecord
	if err := json.Unmarshal(content.Data, &record); err != nil {
		return submissionRecord{}, fmt.Errorf("server: decode bound submission %s: %w", id, err)
	}
	return record, nil
}

// claimDurableSubmission atomically binds key and fingerprint to a content-
// addressed operation identity in OvergoDB before execution starts. If another
// caller or earlier server instance already bound key, alreadyBound is true and
// the existing binding is verified against fingerprint.
func claimDurableSubmission(
	ctx context.Context,
	store *overgodb.Store,
	key string,
	fingerprint [sha256.Size]byte,
	task recipe.Task,
	recipeID artifact.ID,
) (opID artifact.ID, alreadyBound, completed bool, completion operation.Completion, err error) {
	if store == nil {
		return artifact.ID{}, false, false, operation.Completion{}, errors.New("workflow workspace: durable repository required")
	}
	content, err := artifact.JSONContent(submissionRecordContract, submissionRecord{
		Key:         key,
		Fingerprint: hex.EncodeToString(fingerprint[:]),
		Task:        task,
		Recipe:      recipeID,
	})
	if err != nil {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	batch, err := artifact.NewDocumentBatch(
		submissionAliasRoot+key+"/"+content.Descriptor.ID.String(),
		[]artifact.Content{content},
		nil,
		[]artifact.AliasBinding{{Name: submissionAliasRoot + key, Target: content.Descriptor.ID}},
	)
	if err != nil {
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		if errors.Is(err, overgodb.ErrAliasConflict) {
			boundID, found, done, doneCompletion, lookupErr := resolveDurableSubmission(ctx, store, key, fingerprint)
			if lookupErr != nil {
				return artifact.ID{}, false, false, operation.Completion{}, lookupErr
			}
			if !found {
				return artifact.ID{}, false, false, operation.Completion{}, err
			}
			return boundID, true, done, doneCompletion, nil
		}
		return artifact.ID{}, false, false, operation.Completion{}, err
	}
	return content.Descriptor.ID, false, false, operation.Completion{}, nil
}

// markDurableSubmissionDone records a create-only completion document for key
// carrying the operation's durable Run and Outputs so retries after a server
// restart restore completed status without starting a second execution.
func markDurableSubmissionDone(
	ctx context.Context,
	store *overgodb.Store,
	key string,
	fingerprint [sha256.Size]byte,
	task recipe.Task,
	recipeID artifact.ID,
	completion operation.Completion,
) error {
	if store == nil || key == "" {
		return nil
	}
	record := submissionRecord{
		Key:         key,
		Fingerprint: hex.EncodeToString(fingerprint[:]),
		Task:        task,
		Recipe:      recipeID,
		Outputs:     completion.Outputs,
	}
	if completion.Run.Valid() {
		run := completion.Run
		record.Run = &run
	}
	content, err := artifact.JSONContent(submissionRecordContract, record)
	if err != nil {
		return err
	}
	batch, err := artifact.NewDocumentBatch(
		submissionDoneAliasRoot+key+"/"+content.Descriptor.ID.String(),
		[]artifact.Content{content},
		nil,
		[]artifact.AliasBinding{{Name: submissionDoneAliasRoot + key, Target: content.Descriptor.ID}},
	)
	if err != nil {
		return err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil && !errors.Is(err, overgodb.ErrAliasConflict) {
		return err
	}
	return nil
}
