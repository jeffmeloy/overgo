package landing

import (
	"strings"
	"sync"
	"testing"
)

// turnWaitLog is a landing's log that keeps what the landing said and calls waited, once, as it says it waits for one
// of the turns named.
type turnWaitLog struct {
	mu     *sync.Mutex
	said   *strings.Builder
	turns  []string
	waited func()
}

func (w turnWaitLog) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.said.Write(p)
	for _, turn := range w.turns {
		if strings.Contains(string(p), "waits for the turn "+turn) {
			w.waited()
		}
	}
	return len(p), nil
}

// TestALandingsTestsWaitOnNoLaneTest lands a change while other processes hold what had been the test turn of its
// repository, as a run of the lanes held it for each of its tests (no-test-turn, SQA-732): the machine's, and the one
// this package's tests named for their fixtures. The landing's test stage runs at once and the change lands. The stage
// had waited for the turn, 97.1 of the test stages' 186.8 minutes on 2026-12-09 behind single GPU model tests of 15 to
// 23.5 minutes, 735f4d987's 940.6 s for 68 s of tests; landings run one at a time by the repository's commit turn
// (holdTurn), their tests are kept from the card and live data by build constraints, and from timed cells by the quiet
// machine.
func TestALandingsTestsWaitOnNoLaneTest(t *testing.T) {
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"}, shippedCheck)
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	key := repositoryKey(fixture.repo)
	turns := []string{"overgo-test-turn-" + key, "overgo-landing-fixtures-test-turn-" + key}
	let := make(chan struct{})
	free := sync.OnceFunc(func() { close(let) })
	var group sync.WaitGroup
	for _, turn := range turns {
		held := make(chan struct{})
		group.Go(func() { holdTurnNamed(t, turn, held, let) })
		<-held
	}
	var said strings.Builder
	waited := false
	log := turnWaitLog{mu: &sync.Mutex{}, said: &said, turns: turns, waited: func() {
		// The holders let the turn go, so a landing that waits for it ends and says what it ran.
		waited = true
		free()
	}}
	_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: log,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
	free()
	group.Wait()
	log.mu.Lock()
	defer log.mu.Unlock()
	if waited {
		t.Fatalf("the landing's test stage waited for the turn a run of the lanes holds:\n%s", said.String())
	}
	if err != nil || !strings.Contains(said.String(), "land: test ok") {
		t.Fatalf("the landing beside the held turn ended %v; want its test stage run and the change landed:\n%s", err, said.String())
	}
	if committed := fixture.git("show", "HEAD:internal/p/p.go"); !strings.Contains(committed, "shipped") {
		t.Fatalf("the commit holds %q, want the change", committed)
	}
}
