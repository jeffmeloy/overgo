package capabilityruntime

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/heldfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/workflowruntime"
)

// reusedModel is a capability's model of this package, so what a build counts
// for this package is the identity its answers are kept under.
type reusedModel struct{}

// scoreRequest is what a scorer is asked: the observation it scores and the
// protocol it scores it under.
type scoreRequest struct {
	Observation int    `json:"observation"`
	Protocol    string `json:"protocol"`
}

// TestStoredResultIsReusedOnlyUnderItsOwnIdentity serves one request and
// scores its answer through a row of builds over one store, and counts what
// each build executed and scored. The model is a capability of one package and
// the scorer a capability of another, whose request names the observation and
// the protocol, so an answer is kept under the model's identity and the exact
// request, and a score under its observation, its scorer and its protocol.
//
// A build that changed nothing either depends on, though its commit is
// another, executes nothing and scores nothing. A change to the scorer alone
// scores again and executes nothing. A change to a kernel of the model
// executes again, and scores nothing while the answer is the one already
// scored; a change to a file the model reads beside its inventory executes
// again, and so do other bytes in that file under the size and the time it
// had; a mended model executes again and its new answer is scored. While that
// file cannot be read nothing kept is given and every request executes, and
// when it is read again the answer kept under its bytes is given. A
// request for a fresh measurement executes every time, under an identity that
// holds an answer. And a build that counted no identity gives again nothing a
// process before it answered.
func TestStoredResultIsReusedOnlyUnderItsOwnIdentity(t *testing.T) {
	// Not parallel: the package's identities and code scope are this test's to move, and the tests that run in parallel wait for it.
	counted, built := execution, codeScope
	defer func() { execution, codeScope = counted, built }()
	const modelPackage, scorerPackage = "overgo/internal/capabilityruntime", "strings"
	identities := map[string]string{}
	execution = func(pkg string) (string, bool) {
		identity, held := identities[pkg]
		return identity, held
	}

	store, _, program := capabilityFixture(t, "reused")
	selection := modelrecipetest.CandidateExecution(t, store, program)
	preprocessor := filepath.Join(t.TempDir(), "tokenizer.json")
	testcheck.NoError(t, os.WriteFile(preprocessor, []byte("vocabulary"), 0o644))
	heldBlocksWrite := func() bool {
		probeDir := t.TempDir()
		probe := filepath.Join(probeDir, "probe")
		testcheck.NoError(t, os.WriteFile(probe, []byte("ok"), 0o644))
		var set heldfile.Set
		release := testcheck.Must(set.Own(probeDir))(t)
		defer func() { _ = release() }()
		_ = testcheck.Must(set.Identity(probe))(t)
		return os.WriteFile(probe, []byte("rewritten"), 0o644) != nil
	}()
	unreadable := false
	executed, scored, gain := 0, 0, 2
	contract := artifact.JSONContract(artifact.KindOutput, "test.reuse-output.v1")
	model := Reading(JSONScalar[scalarRequest, reusedModel, int](
		"scalar", func(scalarRequest) error { return nil },
		func(context.Context, artifact.Repository, string, recipe.Program, scalarRequest) (reusedModel, error) {
			return reusedModel{}, nil
		},
		func(runtime *workflowruntime.Runtime, bound artifact.ID, _ reusedModel) error {
			return workflowruntime.RegisterJSONStage[scalarRequest, int](runtime, scalarModule, bound, contract, func(request scalarRequest) (int, error) {
				executed++
				// While the model reads it, the file named beside it is held as it was named (holdFile); the table's
				// next write to it finds it given back.
				if !unreadable && heldBlocksWrite && os.WriteFile(preprocessor, []byte("rewritten while read"), 0o644) == nil {
					t.Error("the file named beside the model was written while the request read it")
				}
				return request.Value * gain, nil
			})
		},
	), func(ctx context.Context, store artifact.Repository, path string, execution modelrecipe.CapabilityEvidenceSelection, raw string) (string, func() error, error) {
		if unreadable {
			return "", nil, errors.New("the file beside the model cannot be read")
		}
		return Contents(nil, func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) ([]string, error) {
			return []string{preprocessor}, nil
		})(ctx, store, path, execution, raw)
	})
	scorer := JSONScalar[scoreRequest, *strings.Builder, int](
		"scalar", func(scoreRequest) error { return nil },
		func(context.Context, artifact.Repository, string, recipe.Program, scoreRequest) (*strings.Builder, error) {
			return &strings.Builder{}, nil
		},
		func(runtime *workflowruntime.Runtime, bound artifact.ID, _ *strings.Builder) error {
			return workflowruntime.RegisterJSONStage[scoreRequest, int](runtime, scalarModule, bound, contract, func(request scoreRequest) (int, error) {
				scored++
				return request.Observation + len(request.Protocol), nil
			})
		},
	)
	fresh := false
	measure := func() (answer, score int) {
		t.Helper()
		ctx := t.Context()
		if fresh {
			ctx = FreshRun(ctx)
		}
		got := testcheck.Must(model(ctx, store, "model", selection, `{"value":4}`))(t)
		answer = got.(Measured).Output.(int)
		got = testcheck.Must(scorer(t.Context(), store, "scorer", selection, `{"observation":`+strconv.Itoa(answer)+`,"protocol":"exact"}`))(t)
		return answer, got.(Measured).Output.(int)
	}
	for _, build := range []struct {
		what             string
		change           func()
		executed, scored int
		answer           int
	}{
		{"the first build", func() {
			identities[modelPackage], identities[scorerPackage] = "model-1", "scorer-1"
			codeScope = func() string { return "commit/first" }
		}, 1, 1, 8},
		{"a commit that changes nothing either depends on", func() {
			identities["overgo/internal/trainingworkflow"] = "training-2"
			codeScope = func() string { return "commit/second" }
		}, 1, 1, 8},
		{"a change to the scorer alone", func() { identities[scorerPackage] = "scorer-2" }, 1, 2, 8},
		{"a change to a kernel of the model, the answer the same", func() { identities[modelPackage] = "model-2" }, 2, 2, 8},
		{"a change to a file the model reads beside its inventory", func() {
			testcheck.NoError(t, os.WriteFile(preprocessor, []byte("a longer vocabulary"), 0o644))
		}, 3, 2, 8},
		{"other bytes in that file, under the size and the time it had", func() {
			before := testcheck.Must(os.Stat(preprocessor))(t)
			testcheck.NoError(t, os.WriteFile(preprocessor, []byte("a longer dictionary"), 0o644))
			testcheck.NoError(t, os.Chtimes(preprocessor, before.ModTime(), before.ModTime()))
			if after, err := os.Stat(preprocessor); err != nil || after.Size() != before.Size() || !after.ModTime().Equal(before.ModTime()) {
				t.Fatalf("the file's size and time moved with its bytes: %v", err)
			}
		}, 4, 2, 8},
		{"a mended model", func() { identities[modelPackage], gain = "model-3", 3 }, 5, 3, 12},
		{"the same build again", func() {}, 5, 3, 12},
		{"that file unreadable", func() { unreadable = true }, 6, 3, 12},
		{"that file still unreadable", func() {}, 7, 3, 12},
		{"that file read again", func() { unreadable = false }, 7, 3, 12},
		{"a request for a fresh measurement", func() { fresh = true }, 8, 3, 12},
		{"a second request for a fresh measurement", func() {}, 9, 3, 12},
		{"the answer kept before the measurements", func() { fresh = false }, 9, 3, 12},
		{"a build that counted no identity", func() {
			clear(identities)
			codeScope = func() string { return "process/one" }
		}, 10, 4, 12},
		{"a second process of such a build", func() { codeScope = func() string { return "process/two" } }, 11, 5, 12},
	} {
		build.change()
		answer, score := measure()
		if executed != build.executed || scored != build.scored || answer != build.answer || score != answer+len("exact") {
			t.Fatalf("%s: answer %d scored %d after %d executions and %d scorings; want answer %d scored %d after %d and %d",
				build.what, answer, score, executed, scored, build.answer, build.answer+len("exact"), build.executed, build.scored)
		}
	}
}
