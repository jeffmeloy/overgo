package landing

import (
	"io"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestACheckoutThatPutsTheCardOffTakesNoCardTurn holds a checkout that puts the card off to taking no turn on the card
// for what it leaves out. A change that reaches a lane on the card is landed where no process can take the card's
// turn: the landing commits, and its measured line names the lane as put off. It had passed its test stage and then
// waited for the turn: on 2026-11-27 a clone's merge of the trunk, whose change reached the lanes on the card, waited
// behind a measurement run for lanes it was to leave out. A change that reaches the benchmark's slice measures nothing
// there and says the same, where the benchmark had run on the card whatever the setting.
func TestACheckoutThatPutsTheCardOffTakesNoCardTurn(t *testing.T) {
	// Serial: it names the lane turn and the lanes the tests take, not the host's own, and sets the setting.
	turn, gated := laneTurn, lanes
	laneTurn = func() (string, error) { return "", nil }
	lanes = []lane{{name: "fixture", packages: []string{"./internal/p"}, command: func(string) []string { return []string{"test", "-count=1", "./internal/p"} }}}
	t.Cleanup(func() { laneTurn, lanes = turn, gated })
	t.Setenv(DeferCardEnvironment, "1")
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"}, shippedCheck)
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	var said strings.Builder
	if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
		t.Fatalf("a landing in a checkout that puts the card off was refused: %v\n%s", err, said.String())
	}
	_, measured, _ := strings.Cut(fixture.git("log", "-1", "--format=%B"), "Measured by the gate: ")
	if measured, _, _ = strings.Cut(measured, "\n"); !strings.Contains(measured, "fixture ("+cardPutOff+")") {
		t.Errorf("the landed commit's measured line is %q, want it to name the lane fixture as %s", measured, cardPutOff)
	}

	const result = "cmd/benchmark/result.json"
	benchmark := newSliceFixture(t, map[string]string{"cmd/benchmark/main.go": sliceStub, sliceDocument: `{"task":"inference"}`, result: sliceResult("inf-1", "a", "")})
	l := &landing{Options: Options{Repo: benchmark.repo, Ref: "row/step", Message: []byte("change"), Log: io.Discard},
		paths: []string{result}, details: map[string]string{}, cardOff: true}
	testcheck.NoError(t, l.scorecard(t.Context()))
	if l.details["scorecard"] != cardPutOff || len(l.trailers) != 0 {
		t.Errorf("a change that reaches the benchmark's slice says %q with %d trailers in a checkout that puts the card off, want %q and none", l.details["scorecard"], len(l.trailers), cardPutOff)
	}
}
