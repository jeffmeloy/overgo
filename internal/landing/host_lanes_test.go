package landing

import (
	"io"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func uncachedHeldTurns() string {
	return envsetting.UncachedNeutral(processcontrol.TurnEnvironment, "test checks inherited turn without keying go test cache")
}

// TestAStepCheckRidesOnTheCardTurnItTakes holds the processes a landing starts once it holds the card's turn, for a
// step's check on the card, to riding on its place (card-handover/lane-turn), so none of their tests waits for the
// card on its own, nested go tests included; once the landing gives the turn back, nothing it starts rides on it.
func TestAStepCheckRidesOnTheCardTurnItTakes(t *testing.T) {
	// Serial: it names the lane turn the tests take, not the host's own, and the environment the turn is passed in.
	const name = "overgo-test-landing-card-turn"
	turn := laneTurn
	laneTurn = func() (string, error) { return name, nil }
	t.Cleanup(func() { laneTurn = turn })
	rides := func() bool {
		return slices.ContainsFunc(testcheck.Must(laneEnvironment(lane{}, "OVERGO_DATA_DIGEST=sha256:fixture"))(t), func(variable string) bool {
			return strings.HasPrefix(variable, processcontrol.TurnEnvironment+"=") && strings.Contains(variable, name)
		})
	}
	l := &landing{Options: Options{Log: io.Discard, Ref: "row/step"}}
	testcheck.NoError(t, l.holdCard(t.Context()))
	if !rides() || !strings.Contains(uncachedHeldTurns(), name) {
		t.Errorf("a process starts in %q, want it to ride on the landing's card turn", uncachedHeldTurns())
	}
	// goTests must also inherit TurnEnvironment so nested cmd/gate tests ride the landing's card turn.
	fixture := newRowFixture(t, map[string]string{
		"p/p_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\nfunc TestRides(t *testing.T) {\n\tif !strings.Contains(os.Getenv(\"" + processcontrol.TurnEnvironment + "\"), \"" + name + "\") {\n\t\tt.Fatalf(\"missing inherited turn in %q\", os.Getenv(\"" + processcontrol.TurnEnvironment + "\"))\n\t}\n}\n",
	})
	if _, err := fixture.candidate().goTests(t.Context(), "test", []string{"-count=1", "./p"}); err != nil {
		t.Errorf("goTests did not inherit %s: %v", processcontrol.TurnEnvironment, err)
	}
	// The landing gives the turn back as it ends (Run), and nothing it starts after rides on it.
	testcheck.NoError(t, l.card())
	if rides() {
		t.Error("a process the landing starts after its end rides on the card turn it gave up")
	}
}

// TestALandingRunsNoCycleLane holds a landing to running no lane the re-test after the commit runs: none on the card
// (landings-leave-the-card, the owner's answer of 2026-12-08: the card lanes held 325 of the day's 479 gate minutes),
// and not models-host, the cycle's lane on the host (SQA-702: its stress suites ran before 9 of 13 landings). A change
// that edits a package of each lands while another holds the card's turn, without waiting for it, and runs neither. A
// step's check on the card still runs, after the host's tests and before the lanes (verify-first/do).
func TestALandingRunsNoCycleLane(t *testing.T) {
	// Serial: it names the lane turn and the lanes the tests take, not the host's own.
	const name = "overgo-test-landing-no-card-lane"
	turn, gated := laneTurn, lanes
	laneTurn = func() (string, error) { return name, nil }
	// The host's lane is the table's own, its packages the fixture's.
	host := lanes[slices.IndexFunc(lanes, func(candidate lane) bool { return candidate.name == "models-host" })]
	host.packages, host.find, host.tags, host.command = []string{"./internal/p"}, nil, "", []string{"test", "-json"}
	lanes = []lane{{name: "fixture", packages: []string{"./internal/p"}, command: []string{"test", "-json"}}, host}
	t.Cleanup(func() { laneTurn, lanes = turn, gated })
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p_test.go": laneFixtureTest, "internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"}, shippedCheck)
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	held, let := make(chan struct{}), make(chan struct{})
	var group sync.WaitGroup
	group.Go(heldTurn(t, held, let))
	<-held
	var said strings.Builder
	commit, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
	close(let)
	group.Wait()
	if err != nil || commit == "" {
		t.Fatalf("a landing whose change reaches a lane on the card = %q, %v, with the card's turn held by another; want it landed without the turn:\n%s", commit, err, said.String())
	}
	if strings.Contains(said.String(), "land: lane fixture runs") || strings.Contains(said.String(), "land: lane models-host runs") {
		t.Errorf("the landing ran a lane the re-test runs:\n%s", said.String())
	}
	var order []string
	for _, stage := range (&landing{verifiers: []string{"go test -tags modeltest ./internal/p -run '^TestP$'"}}).checks() {
		order = append(order, stage.name)
	}
	if slices.Index(order, "verify") < slices.Index(order, "test") || slices.Index(order, "verify") > slices.Index(order, "lanes") {
		t.Errorf("a check on the card should run after host tests and before lanes: %v", order)
	}
}
