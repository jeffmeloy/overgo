package landing

import (
	"context"
	"errors"
	"io"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestConcurrentGateMatchesSerialVerdicts forces either stage to refuse
// first, a simultaneous refusal and an interrupted pair. No stage may
// publish results while a reader of the candidate is still running.
func TestConcurrentGateMatchesSerialVerdicts(t *testing.T) {
	t.Parallel()
	t.Run("unchanged discovery and reach", compareParallelEvidence)
	// A cancellation in the preceding verifier must never reach either runner.
	t.Run("cancel before either stage", func(t *testing.T) { waitingUndo(t, true) })
	unavailable := errors.New("memory unavailable")
	budget := func(need uint64) error {
		if need > 16<<30 {
			return unavailable
		}
		return nil
	}
	if !canPairBrowser(32, budget) || canPairBrowser(16, budget) || canPairBrowser(32, func(uint64) error { return unavailable }) {
		t.Fatal("parallel gate exceeded its measured budget")
	}
	for _, first := range []string{"test", "lanes", "both", "interrupt", "neither"} {
		t.Run(first, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, stop := context.WithCancel(t.Context())
				defer stop()
				var entered sync.WaitGroup
				entered.Add(2)
				ran := make(chan string, 2)
				var hostErr, browserErr error
				if first == "test" || first == "both" {
					hostErr = errors.New("host assertion")
				}
				if first == "lanes" || first == "both" {
					browserErr = errors.New("browser assertion")
				}
				part := func(name string, fail error) func(context.Context) error {
					return func(ctx context.Context) error {
						defer func() { ran <- name }()
						entered.Done()
						entered.Wait()
						if first == "interrupt" {
							stop()
						}
						if fail != nil {
							return fail
						}
						if first == "neither" {
							return nil
						}
						<-ctx.Done()
						return ctx.Err()
					}
				}
				parts := runPair(ctx, part("test", hostErr), part("lanes", browserErr))
				if len(ran) != 2 || parts[0].name == parts[1].name {
					t.Fatal("gate left an unfinished stage")
				}
				if (first == "test" || first == "lanes") && parts[0].name != first {
					t.Fatalf("lost first failure %s: %v", first, parts)
				}
				for _, got := range parts {
					want := hostErr
					if got.name == "lanes" {
						want = browserErr
					}
					if first != "neither" && want == nil {
						want = context.Canceled
					}
					if !errors.Is(got.err, want) {
						t.Errorf("%s: got %v, want %v", got.name, got.err, want)
					}
				}
			})
		})
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if (&landing{}).pairBrowser(ctx) {
		t.Fatal("cancelled landing admitted parallel checks")
	}
}

// compareParallelEvidence runs both schedules in a real two-test module.
// A later edit must invalidate the old selection and fail in both cases.
func compareParallelEvidence(t *testing.T) {
	const file = "internal/p/p.go"
	const hostTest = "\nfunc TestHost(t *testing.T) { if a()==\"\" {t.Fatal(\"missing\")} }\n"
	guarded := strings.Replace(pageTest, "_ = b()", `if b()!="page"{t.Fatal("bad page")}`, 1)
	f := newRepoFixture(t, map[string]string{file: pageSource("old"), "internal/p/page_test.go": guarded + hostTest})
	ctx := withLanes(t.Context(), []lane{pageLane})
	base := f.git("rev-parse", "HEAD")
	newLanding := func() *landing {
		return &landing{Options: Options{Repo: f.repo, Log: io.Discard, Ref: "row/do"}, home: trunkAt(t, f.repo), head: base, scratch: t.TempDir(), paths: []string{file}, details: map[string]string{}}
	}
	f.write(file, pageSource("changed"))
	serial, parallel := newLanding(), newLanding()
	testcheck.NoError(t, serial.test(ctx))
	testcheck.NoError(t, serial.lanes(ctx))
	for _, part := range parallel.parallelGate(ctx) {
		testcheck.NoError(t, part.err)
	}
	key := plan.PassedTest("fixture/internal/p", "TestWebUIBrowserPage")
	if !slices.Contains(parallel.passed[""], plan.PassedTest("fixture/internal/p", "TestHost")) || len(serial.verified) != 1 || !reflect.DeepEqual(parallel.passed, serial.passed) || !reflect.DeepEqual(parallel.reaches, serial.reaches) || !slices.Contains(parallel.reaches[key].Functions, file+" b") || parallel.verified[key].Lane != "webui" {
		t.Fatalf("serial host %v browser %v, concurrent host %v browser %v", serial.passed, serial.reaches, parallel.passed, parallel.reaches)
	}
	f.write(file, strings.Replace(pageSource("changed"), "page", "broken", 1))
	serial, parallel = newLanding(), newLanding()
	testcheck.NoError(t, serial.test(ctx))
	if err := serial.lanes(ctx); err == nil || !strings.Contains(err.Error(), "bad page") {
		t.Fatalf("serial failure: %v", err)
	}
	parts := parallel.parallelGate(ctx)
	for _, part := range parts {
		if part.name == "lanes" && (part.err == nil || !strings.Contains(part.err.Error(), "bad page")) {
			t.Fatalf("concurrent failure: %v", parts)
		}
	}
	f.write(file, pageSource(""))
	if err := newLanding().test(ctx); err == nil || !strings.Contains(err.Error(), "missing") {
		t.Fatalf("serial host failure: %v", err)
	}
	for _, part := range newLanding().parallelGate(ctx) {
		if part.name == "test" && (part.err == nil || !strings.Contains(part.err.Error(), "missing")) {
			t.Fatalf("concurrent host failure: %v", part)
		}
	}
}
