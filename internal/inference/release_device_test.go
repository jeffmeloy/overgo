package inference

import (
	"context"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/capabilityruntime"
	"overgo/internal/devicestats"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// releaseFixture is a runner on the hermetic model and the continuous generator over its one-sequence batch, as a
// served model's parks see them: what requests run on and its batch.
type releaseFixture struct {
	runner    *Runner
	batch     *ContinuousBatch
	generator *ContinuousGenerator
	prompt    []tokenizer.TokenID
}

func newReleaseFixture(t *testing.T) releaseFixture {
	t.Helper()
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, testutil.HermeticLlamaGGUF(t, 16), OpenOptions{}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { _ = runner.Close() })
	batch := testcheck.Must(runner.NewContinuousBatch(ContinuousBatchOptions{MaxSequences: 1}))(t)
	ctx, cancel := context.WithCancel(context.Background())
	generator := &ContinuousGenerator{
		runner: runner, batch: batch, options: modelapi.ContinuousGeneratorOptions{MaxSequences: 1},
		ctx: ctx, cancel: cancel,
		submit: make(chan continuousGenerateRequest, 1), done: make(chan struct{}),
	}
	go generator.run()
	t.Cleanup(func() { testcheck.NoError(t, generator.Close(context.Background())) })
	return releaseFixture{runner: runner, batch: batch, generator: generator, prompt: []tokenizer.TokenID{1, 4, 2}}
}

// generate decodes the fixture's prompt on generate, the runner's or its generator's.
func (fixture releaseFixture) generate(
	t *testing.T, generate func(context.Context, string, modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error), cached bool,
) ([]tokenizer.TokenID, error) {
	t.Helper()
	sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	ids, _, err := generate(t.Context(), "", modelapi.GenerateOptions{
		PromptTokenIDs: fixture.prompt, MaxNewTokens: 4, ContinueAfterEOG: true, CachePrompt: cached, Sampler: sampler,
	})
	return ids, err
}

// holdSequence holds a sequence of the batch, as a running request does, until the returned release.
func (fixture releaseFixture) holdSequence(t *testing.T) func() {
	t.Helper()
	held := testcheck.Must(fixture.batch.Step(t.Context(), []SequenceBatchInput{{ID: 1, Tokens: fixture.prompt}}))(t)
	if len(held) != 1 {
		t.Fatalf("the held sequence's step answered %d outputs", len(held))
	}
	return func() { testcheck.NoError(t, fixture.batch.Remove(t.Context(), 1)) }
}

// TestARunnerReleasesAndRestoresItsDevice: a runner and its continuous generator give back everything they hold on the
// card and load it back through the open's load, without reopening the model. After a release the runner's card state
// is the zero one it holds before its load (the prompt cache a request left is dropped with it) and every operation is
// refused; the release answers its restore, which loads it back once, and after it the runner generates what it
// generated before, token for token, directly and through its continuous generator. A release while a sequence of the
// batch is held, its request still running, or of a runner already parked, is refused before it leaves the card and
// answers no restore. On the card, TestARunnerReleasesItsCardMemory holds the memory itself to the bytes before the load.
func TestARunnerReleasesAndRestoresItsDevice(t *testing.T) {
	fixture := newReleaseFixture(t)
	runner := fixture.runner
	var park capabilityruntime.ResidentPark = runner

	before := testcheck.Must(fixture.generate(t, runner.Generate, true))(t)
	continuedBefore := testcheck.Must(fixture.generate(t, fixture.generator.Generate, false))(t)
	if reflect.ValueOf(runner.held).IsZero() {
		t.Fatal("the runner keeps no card state of its own after a cached request")
	}

	unhold := fixture.holdSequence(t)
	if restore, err := fixture.batch.ReleaseDevice(t.Context()); !errors.Is(err, errSequencesHeld) || restore != nil {
		t.Fatalf("a batch holding a request's sequence released the card (%v), answering a restore %t", err, restore != nil)
	}
	if _, err := fixture.generate(t, runner.Generate, false); err != nil {
		t.Fatalf("the runner a refused release left does not serve: %v", err)
	}
	unhold()

	restore := testcheck.Must(fixture.generator.ReleaseDevice(t.Context()))(t)
	if restore == nil {
		t.Fatal("a release that left the card answered no restore")
	}
	if !reflect.ValueOf(runner.held).IsZero() {
		t.Fatalf("after a release the runner holds card state %+v, want none, as before its load", runner.held)
	}
	if _, err := fixture.generate(t, runner.Generate, false); err == nil {
		t.Fatal("a parked runner generated")
	}
	if again, err := park.ReleaseDevice(t.Context()); err == nil || again != nil {
		t.Fatalf("a parked runner released its card again (%v), answering a restore %t", err, again != nil)
	}
	testcheck.NoError(t, restore(t.Context()))
	if err := restore(t.Context()); err == nil {
		t.Fatal("a runner on the card restored again")
	}

	if after := testcheck.Must(fixture.generate(t, runner.Generate, true))(t); !slices.Equal(after, before) {
		t.Fatalf("after a restore the runner generated %v, before the release %v", after, before)
	}
	if after := testcheck.Must(fixture.generate(t, fixture.generator.Generate, false))(t); !slices.Equal(after, continuedBefore) {
		t.Fatalf("after a restore the continuous generator generated %v, before the release %v", after, continuedBefore)
	}
}

// servedGenerator is a continuous generator served by a session director, which parks it (capabilityruntime.Parkable).
type servedGenerator struct{ *ContinuousGenerator }

func (served servedGenerator) Park() capabilityruntime.ResidentPark {
	return served.ContinuousGenerator
}

// TestAReleaseRefusedBeforeParkingLeavesAdmissionHealthy: a park of a served continuous generator whose release is
// refused before the runner leaves the card, a request's sequence still held (errSequencesHeld), fails without a job
// and leaves the model serving: the next lease is admitted and generates. Restoring a runner that never left the card
// failed ("not parked"), and the director took that failure for a lost model, refusing every lease after it. A park once
// the sequence ends releases the runner, runs its job with the runner off the card, and the model serves again after it
// as it served before.
func TestAReleaseRefusedBeforeParkingLeavesAdmissionHealthy(t *testing.T) {
	fixture := newReleaseFixture(t)
	director := testcheck.Must(capabilityruntime.NewResidentModelSessionDirector("test", "host", 1, servedGenerator{fixture.generator}))(t)
	t.Cleanup(func() { director.Close(context.Background()) })
	before := testcheck.Must(fixture.generate(t, fixture.generator.Generate, false))(t)
	served := func() []tokenizer.TokenID {
		t.Helper()
		lease := testcheck.Must(director.Lease(t.Context(), -1))(t)
		defer func() { testcheck.NoError(t, lease.Release()) }()
		return testcheck.Must(fixture.generate(t, lease.Model().Generate, false))(t)
	}

	unhold := fixture.holdSequence(t)
	ran := false
	err := director.ParkResident(t.Context(), "training run", func(context.Context) error {
		ran = true
		return nil
	})
	if !errors.Is(err, errSequencesHeld) || ran {
		t.Fatalf("a park while a request's sequence is held = %v, its job run %t; want the batch's refusal and no job", err, ran)
	}
	unhold()
	if after := served(); !slices.Equal(after, before) {
		t.Fatalf("the lease after a refused park generated %v, before it %v", after, before)
	}

	testcheck.NoError(t, director.ParkResident(t.Context(), "training run", func(context.Context) error {
		ran = true
		if _, err := fixture.generate(t, fixture.runner.Generate, false); !errors.Is(err, errRunnerParked) {
			t.Errorf("the parked runner generated during the park's job: %v", err)
		}
		return nil
	}))
	if !ran {
		t.Fatal("a park with no sequence held ran no job")
	}
	if after := served(); !slices.Equal(after, before) {
		t.Fatalf("the lease after a park generated %v, before it %v", after, before)
	}
}

// cardStateEntries are the functions that alone reach the runner's card state field (Runner.held): the lock that
// yields the runner held (lockCard, which lockOpen and onCard take) and the reading lock's view (readCard).
var cardStateEntries = []string{"lockCard", "readCard"}

// cardReadingWriters are the functions that alone write what a reading of the card takes (cardReading), each holding
// the runner's reading lock as it does: the card's load and its release.
var cardReadingWriters = []string{"loadCardLocked", "releaseCardLocked"}

// TestNoCardStateIsReadOutsideTheRunnersLock: no code of the runner reads its card state without its lock, by
// construction. The runner holds its card state (cardState) in one field that is not embedded, so no method of the
// runner reaches a card field by name: only a held runner (heldRunner) does, and only the lock makes one. The check
// reads the package's source, deterministically: only the lock's takers name the field or build a held runner; what a
// reading takes beside the lock (cardReading) is written only by the card's load and release, under the reading lock;
// and the realized residency, read without the lock, is written once, by the open's first load. The runtime half: a
// reading taken inside a generation, which holds the runner's lock, completes beside it, and readings of every kind
// run beside a release and a restore (go test -race holds them free of a data race).
func TestNoCardStateIsReadOutsideTheRunnersLock(t *testing.T) {
	files := token.NewFileSet()
	var decls []*ast.FuncDecl
	var runnerType *ast.StructType
	entries, err := os.ReadDir(".")
	testcheck.NoError(t, err)
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file := testcheck.Must(parser.ParseFile(files, name, nil, parser.SkipObjectResolution))(t)
		for _, decl := range file.Decls {
			switch decl := decl.(type) {
			case *ast.FuncDecl:
				decls = append(decls, decl)
			case *ast.GenDecl:
				for _, spec := range decl.Specs {
					if typed, ok := spec.(*ast.TypeSpec); ok && typed.Name.Name == "Runner" {
						runnerType, _ = typed.Type.(*ast.StructType)
					}
				}
			}
		}
	}
	if runnerType == nil {
		t.Fatal("the package declares no Runner struct")
	}
	held := false
	for _, field := range runnerType.Fields.List {
		named, _ := field.Type.(*ast.Ident)
		if named == nil || named.Name != "cardState" {
			continue
		}
		if len(field.Names) == 0 {
			t.Fatal("the runner embeds its card state, so every method of the runner reads its card fields without the lock")
		}
		held = len(field.Names) == 1 && field.Names[0].Name == "held"
	}
	if !held {
		t.Fatal("the runner holds no card state field named held")
	}

	residencyWrites := 0
	for _, decl := range decls {
		name := files.Position(decl.Pos()).Filename + ": " + decl.Name.Name
		readingLocked := false
		ast.Inspect(decl, func(node ast.Node) bool {
			switch node := node.(type) {
			case *ast.SelectorExpr:
				if node.Sel.Name == "held" && !slices.Contains(cardStateEntries, decl.Name.Name) {
					t.Errorf("%s names the runner's card state field outside the lock", name)
				}
				if node.Sel.Name == "Lock" {
					if inner, ok := node.X.(*ast.SelectorExpr); ok && inner.Sel.Name == "reading" {
						readingLocked = true
					}
				}
			case *ast.CompositeLit:
				if typed, ok := node.Type.(*ast.Ident); ok && typed.Name == "heldRunner" && len(node.Elts) != 0 &&
					!slices.Contains(cardStateEntries, decl.Name.Name) {
					t.Errorf("%s builds a held runner outside the lock", name)
				}
			case *ast.AssignStmt:
				for _, target := range node.Lhs {
					field := writtenField(target)
					switch {
					case field == "realizedResidency":
						residencyWrites++
					case slices.Contains([]string{"worker", "cuda", "rawWeights"}, field) &&
						!slices.Contains(cardReadingWriters, decl.Name.Name):
						t.Errorf("%s writes the card's %s, which a reading takes, outside the card's load and release", name, field)
					}
				}
			case *ast.UnaryExpr:
				if field := writtenField(node.X); node.Op == token.AND && slices.Contains([]string{"worker", "cuda", "rawWeights"}, field) &&
					!slices.Contains(cardReadingWriters, decl.Name.Name) {
					t.Errorf("%s hands out the card's %s, which a reading takes, outside the card's load and release", name, field)
				}
			}
			return true
		})
		if slices.Contains(cardReadingWriters, decl.Name.Name) && !readingLocked {
			t.Errorf("%s writes what a reading takes without the reading lock", name)
		}
	}
	if residencyWrites != 1 {
		t.Errorf("the realized residency is written at %d places, want the open's first load alone", residencyWrites)
	}

	fixture := newReleaseFixture(t)
	runner := fixture.runner
	readings := []func(context.Context) error{
		func(ctx context.Context) error { _, err := runner.DeviceMemoryStats(ctx); return err },
		func(ctx context.Context) error { _, err := runner.DeviceMemory(ctx); return err },
		func(ctx context.Context) error { _, err := runner.CardReadings(ctx); return err },
		func(ctx context.Context) error { _, err := runner.DeviceUUID(ctx); return err },
		func(ctx context.Context) error { _, err := runner.DeviceExecutionStats(ctx); return err },
		func(ctx context.Context) error { _, err := runner.ExpertProfile(ctx); return err },
		func(ctx context.Context) error { return runner.ReserveDeviceMemory(ctx, 1) },
		func(context.Context) error {
			_, _, _, _ = runner.RealizedResidency(), runner.DeviceResident(), runner.SpeculativeDraftTokens(), runner.SpeculatesByDefault()
			return nil
		},
	}
	readAll := func(ctx context.Context) {
		for _, read := range readings {
			// The hermetic runner holds no device worker: a reading of the worker is refused, and only how it takes the
			// card is under test.
			if err := read(ctx); err != nil && !errors.Is(err, devicestats.ErrNoDeviceWorker) {
				t.Errorf("a reading of the card failed: %v", err)
			}
		}
	}
	insideGeneration := false
	sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
	_, _, err = runner.Generate(t.Context(), "", modelapi.GenerateOptions{
		PromptTokenIDs: fixture.prompt, MaxNewTokens: 1, ContinueAfterEOG: true, Sampler: sampler,
		OnPromptEvaluated: func(modelapi.PromptEvaluation) {
			if runner.mu.TryLock() {
				runner.mu.Unlock()
				t.Error("a generation evaluated its prompt without the runner's lock")
			}
			readAll(t.Context())
			insideGeneration = true
		},
	})
	testcheck.NoError(t, err)
	if !insideGeneration {
		t.Fatal("the generation evaluated no prompt, so no reading was taken inside it")
	}

	parked := make(chan struct{})
	var readers sync.WaitGroup
	for range readings {
		readers.Go(func() {
			for {
				select {
				case <-parked:
					return
				default:
					readAll(context.Background())
				}
			}
		})
	}
	restore := testcheck.Must(fixture.generator.ReleaseDevice(t.Context()))(t)
	testcheck.NoError(t, restore(t.Context()))
	close(parked)
	readers.Wait()
}

// writtenField is the field an assignment's target or an address taken writes, its selector's name; empty for another.
func writtenField(target ast.Expr) string {
	if selector, ok := target.(*ast.SelectorExpr); ok {
		return selector.Sel.Name
	}
	return ""
}
