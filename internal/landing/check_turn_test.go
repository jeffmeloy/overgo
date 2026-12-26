package landing

import (
	"strings"
	"sync"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestACheckOnTheCardHoldsTheCardsTurn lands a change that reaches no lane on the card but whose step's check runs on
// it, while another process holds the card's turn (check-turn/do): the landing waits for the turn, the stages of the
// files' form passed, before it runs the check, and before every suite (verify-first/do, SQA-516), so the check's
// processes ride on its place. A landing took the turn only for a
// change reaching a card lane, and tabfm-cases/do's check, its trainer stepping on the card, took the card per context,
// each waiting out a render's clip.
func TestACheckOnTheCardHoldsTheCardsTurn(t *testing.T) {
	t.Parallel()
	name := testcheck.MachineName("check-turn")
	ctx := withLanes(atLaneTurn(t.Context(), name), nil)
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify = "go test -tags modeltest ./internal/p -run '^TestA$' -count=1"
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the row's check")
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	fixture.write("internal/p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n")
	held, let := make(chan struct{}), make(chan struct{})
	var group sync.WaitGroup
	group.Go(heldTurn(t, ctx, held, let))
	<-held
	freed := make(chan struct{})
	var said strings.Builder
	var before string
	var heldDuringCheck, reachedLanes, heldDuringLanes bool
	observe := func(stage string) {
		switch {
		case strings.HasSuffix(stage, ": verify"):
			heldDuringCheck = strings.Contains(uncachedHeldTurns(), name)
		case strings.HasSuffix(stage, ": lanes"):
			reachedLanes = true
			heldDuringLanes = strings.Contains(uncachedHeldTurns(), name)
		}
	}
	landed := make(chan error, 1)
	group.Go(func() {
		_, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do",
			Log:     freedLog{stage: observe, freed: sync.OnceFunc(func() { before = said.String(); close(freed) }), said: &said},
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
		landed <- err
	})
	select {
	case <-freed:
	case err := <-landed:
		close(let)
		group.Wait()
		t.Fatalf("the landing ended, %v, without waiting for the card's turn before its check on the card:\n%s", err, said.String())
	}
	close(let)
	group.Wait()
	if err := <-landed; err != nil {
		t.Fatalf("the landing refused once the turn was free: %v", err)
	}
	if !heldDuringCheck || !reachedLanes || heldDuringLanes {
		t.Errorf("device reservation during verification=%t, reached host lanes=%t, still reserved=%t", heldDuringCheck, reachedLanes, heldDuringLanes)
	}
	if !strings.Contains(before, "land: form ok") || !strings.Contains(before, "land: invariants ok") || !strings.Contains(before, "land: test ok") || strings.Contains(before, "land: verify ok") {
		t.Errorf("the landing waited for the card's turn before its host stages passed, or ran its card check without the turn:\n%s", before)
	}
}
