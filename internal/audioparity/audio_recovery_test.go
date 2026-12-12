//go:build modeltest

package audioparity

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

func TestAudioPublicationRecoveryAcceptance(t *testing.T) {
	t.Parallel()
	l := newAdapterLifecycle(t)
	step := l.update(t, l.batcher(t, nil))
	commit := strings.TrimSpace(baselineCommand(t, l.fixture.root, "git", "rev-parse", "HEAD"))
	handler := newAudioHTTPFixture(t, l.store, l.base, l.policy, commit)
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, audioHTTPRequest(t, l.base, l.fixture.payload, true))
	if response.Code != http.StatusOK {
		t.Fatalf("predecessor HTTP inference: %d", response.Code)
	}
	directory := filepath.Join(l.roots.Checkpoints, "complete")
	checkpoint := l.publish(t, directory, step.Stream)
	// The standard publisher owns staging and rename. Interrupt after the real
	// weight write but before checkpoint publication, then prove no partial target.
	spec := trainingprogram.CheckpointSpec{RunPlan: checkpoint.RunPlan, Program: checkpoint.Program, Model: checkpoint.Model, Dataset: checkpoint.Dataset, Split: checkpoint.Split,
		Stream: checkpoint.Stream, Optimizer: checkpoint.Optimizer, ParameterCount: checkpoint.ParameterCount, RNG: checkpoint.RNG, Processors: checkpoint.Processors, Lineage: checkpoint.Lineage}
	partial := filepath.Join(l.roots.Checkpoints, "interrupted")
	interrupted := errors.New("injected publication-boundary interruption")
	_, err := trainingprogram.PublishCheckpoint(partial, spec, func(stage string) error {
		if err := l.adapter.SaveWeights(stage, l.binding); err != nil {
			return err
		}
		return interrupted
	})
	if !errors.Is(err, interrupted) {
		t.Fatalf("publication interruption: %v", err)
	}
	if _, err := os.Stat(partial); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("partial checkpoint target visible")
	}
	if _, err := trainingprogram.LoadCheckpoint(partial); err == nil {
		t.Fatal("partial checkpoint loaded")
	}
	if complete, err := trainingprogram.LoadCheckpoint(directory); err != nil || complete.ID() != checkpoint.ID() {
		t.Fatal("predecessor checkpoint changed")
	}
	batch, err := checkpoint.Batch("recovery/checkpoint", directory)
	testcheck.NoError(t, err)
	fault := &vadFaultRepository{Repository: l.store, fail: true}
	head, sequence := l.store.Head()
	if _, err := artifact.CommitBatch(t.Context(), fault, batch); !errors.Is(err, errVADPublication) {
		t.Fatalf("store publication interruption: %v", err)
	}
	if current, count := l.store.Head(); current != head || count != sequence {
		t.Fatal("failed checkpoint batch advanced store")
	}
	if _, found, err := l.store.Artifact(t.Context(), checkpoint.ID()); err != nil || found {
		t.Fatal("failed checkpoint batch published an artifact")
	}
	candidate, err := modelrecipe.AdaptedTranscriptionDefinition(l.base, checkpoint.ID())
	testcheck.NoError(t, err)
	priorVerification, err := modelrecipetest.PublishVerification(t.Context(), l.store, "recovery/predecessor-verification", l.base.ID)
	testcheck.NoError(t, err)
	refuseActivation := func() {
		t.Helper()
		if err := modelrecipe.ActivateCapability(t.Context(), l.store, candidate, priorVerification, recipe.EvidenceParity, "attempt to reuse predecessor evidence for a different candidate"); err == nil {
			t.Fatal("candidate activated with predecessor evidence")
		}
		active, _, err := modelrecipe.ResolveActiveCapability(t.Context(), l.store, l.base.Model, recipe.TaskTranscription)
		if err != nil || active.Definition.ID != l.base.ID {
			t.Fatalf("failed activation displaced predecessor: %v", err)
		}
	}
	refuseActivation()
	if session, err := speechrecognition.LoadSession(t.Context(), l.store, candidate.ID, adapterAcceptanceMemory); err == nil {
		session.Close(t.Context())
		t.Fatal("unpublished checkpoint admitted execution")
	}
	l.commit(t, batch, nil)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), l.store, "recovery/candidate", candidate); err != nil {
		t.Fatal(err)
	}
	// Once all dependencies exist, refusal must still preserve the predecessor:
	// its verification cannot authorize this distinct, fully published candidate.
	refuseActivation()
	alias := artifact.AliasBinding{Name: "test/audio-recovery/checkpoint", Target: checkpoint.ID()}
	l.commit(t, artifact.Batch{Key: alias.Name, Aliases: []artifact.AliasBinding{alias}}, nil)
	backupRoots := newPrivateDataRoot(t)
	stageDirInRoot(t, backupRoots.Models, l.roots.Models)
	stageDirInRoot(t, backupRoots.Checkpoints, l.roots.Checkpoints)
	stageDirInRoot(t, backupRoots.Datasets, l.roots.Datasets)
	backup := backupRoots.Store
	backupReport, err := l.store.Backup(t.Context(), backup)
	head, sequence = backupReport.Head, backupReport.Sequence
	testcheck.NoError(t, err)
	// Only the new isolated backup is damaged. Discover the active journal via
	// the storage owner's layout classification, not a second filename authority.
	entries, err := os.ReadDir(backup)
	testcheck.NoError(t, err)
	var journal string
	for _, entry := range entries {
		if !entry.IsDir() && entry.Name() == "overgodb.log" {
			if journal != "" {
				t.Fatal("ambiguous active journal")
			}
			journal = filepath.Join(backup, entry.Name())
		}
	}
	if journal == "" {
		t.Fatal("backup has no active journal")
	}
	file, err := os.OpenFile(journal, os.O_WRONLY|os.O_APPEND, 0)
	testcheck.NoError(t, err)
	_, writeErr := file.Write([]byte{0}) // A strict prefix of a record header.
	testcheck.NoError(t, errors.Join(writeErr, file.Close()))
	recovered, err := overgodb.Open(backup)
	testcheck.NoError(t, err)
	defer recovered.Close()
	if actual, count := recovered.Head(); actual != head || count != sequence {
		t.Fatal("torn-tail recovery changed committed prefix")
	}
	assertCheckpoint := func(store *overgodb.Store) {
		id, found, err := store.ResolveAlias(t.Context(), alias.Name)
		if err != nil || !found || id != checkpoint.ID() {
			t.Fatalf("checkpoint alias not restored: %v", err)
		}
		content, err := artifact.RequireTypedContent(t.Context(), store, id)
		testcheck.NoError(t, err)
		actual, err := trainingprogram.ParseCheckpoint(content.Data)
		if err != nil || actual.ID() != checkpoint.ID() || actual.Resume != checkpoint.Resume {
			t.Fatalf("restored checkpoint state differs: %v", err)
		}
	}
	assertCheckpoint(recovered)
	// Releasing everything the recovered store's live set does not reach
	// proves the checkpoint and the candidate need nothing outside it.
	report, err := overgodb.Release(t.Context(), recovered, nil, overgodb.RetentionPolicy{}, func(artifact.Descriptor) bool { return true })
	if err != nil || report.Retained == 0 {
		t.Fatalf("audio store release: %v", err)
	}
	assertCheckpoint(recovered)
	loaded, err := speechrecognition.LoadSession(t.Context(), recovered, candidate.ID, adapterAcceptanceMemory)
	if err != nil {
		t.Fatalf("released audio candidate cannot reload: %v", err)
	}
	testcheck.NoError(t, loaded.Close(t.Context()))
	if current, count := l.store.Head(); current != head || count != sequence {
		t.Fatal("recovery drill modified source store")
	}
	// A rejected update can resume only through the existing exact authority.
	uninterrupted := l.update(t, l.batcher(t, &trainingdata.StreamState{Identity: checkpoint.Stream.Identity, Position: checkpoint.Stream.Position}))
	expectedWeights := adapterWeights(t, l.adapter, l.binding)
	expectedOptimizer, err := l.adapter.OptimizerSnapshot()
	testcheck.NoError(t, err)
	l.spec.Initial = trainingprogram.InitialStateSpec{Checkpoint: checkpoint.ID()}
	plan, err := trainingprogram.CompileTrainingRunPlanFromRepository(t.Context(), l.store, l.spec)
	testcheck.NoError(t, err)
	_, err = trainingworkflow.RestoreInputProjection(directory, l.adapter, l.binding, plan,
		trainingprogram.ResumeAuthority{Model: l.base.Model, Stream: checkpoint.Stream, OptimizerPlan: l.adapter.Program().OptimizerIdentity()}, l.rng(checkpoint.Stream.Position))
	testcheck.NoError(t, err)
	next := l.update(t, l.batcher(t, &trainingdata.StreamState{Identity: checkpoint.Stream.Identity, Position: checkpoint.Stream.Position}))
	actualOptimizer, err := l.adapter.OptimizerSnapshot()
	if err != nil || next != uninterrupted || !slices.Equal(expectedWeights, adapterWeights(t, l.adapter, l.binding)) || !reflect.DeepEqual(expectedOptimizer, actualOptimizer) {
		t.Fatal("recovered update differs in source, loss, weights or optimizer")
	}
	t.Log("real adapter weight-write and store-publication interruption, preserved predecessor, isolated backup torn-tail recovery and compaction, exact checkpoint state and resumed source/update; canonical user stores unchanged")
}
