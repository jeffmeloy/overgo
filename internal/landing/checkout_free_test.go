package landing

import (
	"bytes"
	"errors"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// freedLog is a landing's log that says when the landing let the checkout go where freed is set, and when it said it
// waits for the turn named where waits is set, and keeps what it said when said is set.
type freedLog struct {
	stage func(string)
	freed func()
	turn  string
	waits func()
	said  *strings.Builder
}

func (f freedLog) Write(p []byte) (int, error) {
	if f.stage != nil && bytes.HasPrefix(p, []byte("land: stage ")) {
		f.stage(strings.TrimSpace(string(p)))
	}
	if f.freed != nil && bytes.Contains(p, []byte("the checkout is free")) {
		f.freed()
	}
	if f.waits != nil && bytes.Contains(p, []byte("waits for the turn "+f.turn+",")) {
		f.waits()
	}
	if f.said != nil {
		f.said.Write(p)
	}
	return len(p), nil
}

// TestALandingWaitingOnARunLeavesTheCheckoutFree lands a change whose lane is reached while another holds the lane
// turn, as a measurement run does for hours. The landing lets the checkout go once its host stages pass: the lead
// then changes the file the landing ships and edits another, and lets the turn go. The lane ran on the change as it
// stood, whose test the lead's change would fail; the commit is that change, not the checkout as it then stood; the
// lead's two edits are left uncommitted as edited; and the worktree the stages read is kept in the checkout's process
// state, for the next landing.
func TestALandingWaitingOnARunLeavesTheCheckoutFree(t *testing.T) {
	t.Parallel()
	ctx := withLanes(atLaneTurn(t.Context(), testcheck.MachineName("checkout-free-turn")), []lane{{name: "fixture", packages: []string{"./internal/p"}, command: []string{"test", "-json"}}})
	answer := func(value string) string {
		return "package p\n\nfunc a() string { return \"" + value + "\" }\n"
	}
	const check = "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n"
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p_test.go": laneFixtureTest, "internal/p/shipped_model_test.go": shippedModelTest, "internal/p/p.go": answer("base"), "docs/notes.txt": "base\n"}, shippedOnTheCard)
	fixture.git("config", "core.autocrlf", "false")
	fixture.write("internal/p/p.go", answer("shipped"))
	fixture.write("internal/p/p_test.go", check)

	held, let := make(chan struct{}), make(chan struct{})
	var group sync.WaitGroup
	group.Go(heldTurn(t, ctx, held, let))
	<-held
	freed := make(chan struct{})
	log := freedLog{freed: sync.OnceFunc(func() { close(freed) })}
	landed := make(chan error, 1)
	group.Go(func() {
		_, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: log,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
		landed <- err
	})
	select {
	case <-freed:
	case err := <-landed:
		close(let)
		group.Wait()
		t.Fatalf("the landing ended, %v, without letting the checkout go while the turn was held", err)
	}
	fixture.write("internal/p/p.go", answer("edited"))
	fixture.write("docs/notes.txt", "the lead's next row\n")
	close(let)
	group.Wait()
	if err := <-landed; err != nil {
		t.Fatalf("the landing refused once the checkout was edited: %v", err)
	}
	if committed := fixture.git("show", "HEAD:internal/p/p.go"); !strings.Contains(committed, "shipped") {
		t.Fatalf("the commit holds %q, want the change as it stood when the checkout was let go", committed)
	}
	if held := fixture.read("internal/p/p.go"); !strings.Contains(held, "edited") || fixture.read("docs/notes.txt") != "the lead's next row\n" {
		t.Fatal("the lead's edits made while the landing waited were not left as edited")
	}
	if status := fixture.git("status", "--porcelain"); strings.Count(status, "\n") != 1 || !strings.Contains(status, "docs/notes.txt") || !strings.Contains(status, "internal/p/p.go") {
		t.Fatalf("the checkout's uncommitted work = %q, want the lead's two edits alone", status)
	}
	if trees := fixture.git("worktree", "list", "--porcelain"); strings.Count(trees, "worktree ") != 2 ||
		!strings.Contains(trees, processlock.StateDirectory+"/"+processlock.LandingCandidate.Name()+"0") {
		t.Fatalf("the worktrees are\n%s\nwant the checkout and the one the stages read, kept in its process state", trees)
	}
}

// TestALandingThatFindsTheCardFreeGivesUpItsCommitTurn lands a change whose lane is reached while no process holds the
// card's turn (SQA-261): the landing lets the commit turn go before it takes the card's turn all the same, since a card
// found free can be taken before the landing takes it, and the landing would then wait for the card holding the commit
// turn; and it lands.
func TestALandingThatFindsTheCardFreeGivesUpItsCommitTurn(t *testing.T) {
	t.Parallel()
	ctx := withLanes(atLaneTurn(t.Context(), testcheck.MachineName("free-card-turn")), []lane{{name: "fixture", packages: []string{"./internal/p"}, command: []string{"test", "-json"}}})
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p_test.go": laneFixtureTest, "internal/p/shipped_model_test.go": shippedModelTest, "internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n"}, shippedOnTheCard)
	fixture.git("config", "core.autocrlf", "false")
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	freed := false
	_, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: freedLog{freed: func() { freed = true }},
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
	if err != nil {
		t.Fatalf("the landing with the card free refused: %v", err)
	}
	if !freed {
		t.Fatal("a landing that found the card free took the card's turn holding the commit turn")
	}
	if committed := fixture.git("show", "HEAD:internal/p/p.go"); !strings.Contains(committed, "shipped") {
		t.Fatalf("the commit holds %q, want the change", committed)
	}
}

// landBesideACommit lands a change whose lane is reached while another holds the lane turn, and once the landing says
// it waits for that turn takes the repository's commit turn it gave up and commits, as another session's report does,
// and lets the turn go. The landing says the checkout is free before it looks at the turn, so a turn let go on that
// line alone could be gone by the look, and the landing took it without a wait. The lane turn is the one named, the
// test's own. It returns the fixture, the commit made, what the landing said and how it ended.
func landBesideACommit(t *testing.T, turn string) (fixture *repoFixture, moved, said string, landing error) {
	ctx := withLanes(atLaneTurn(t.Context(), turn), []lane{{name: "fixture", packages: []string{"./internal/p"}, command: []string{"test", "-json"}}})
	fixture = newCheckedFixture(t, map[string]string{"internal/p/p_test.go": laneFixtureTest, "internal/p/shipped_model_test.go": shippedModelTest, "internal/p/p.go": "package p\n\nfunc a() string { return \"base\" }\n", "docs/notes.txt": "base\n"}, shippedOnTheCard)
	fixture.git("config", "core.autocrlf", "false")
	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")

	held, let := make(chan struct{}), make(chan struct{})
	var group sync.WaitGroup
	group.Go(heldTurn(t, ctx, held, let))
	<-held
	waiting := make(chan struct{})
	var log strings.Builder
	landed := make(chan error, 1)
	group.Go(func() {
		_, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Quiet: turn + "-machine", Log: freedLog{turn: turn, waits: sync.OnceFunc(func() { close(waiting) }), said: &log},
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")})
		landed <- err
	})
	select {
	case <-waiting:
	case err := <-landed:
		close(let)
		group.Wait()
		t.Fatalf("the landing ended, %v, without waiting on the lane turn:\n%s", err, log.String())
	}
	if release, err := processcontrol.HoldResource(turn + "-machine"); !errors.Is(err, processcontrol.ErrResourceBusy) {
		if release != nil {
			_ = release()
		}
		t.Errorf("the landing released its machine share before taking the card: %v", err)
	}
	path := filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingTurnLock.Name())
	lock, err := processlock.Acquire(path, clioptions.PrivateFileMode)
	if err == nil {
		err = lock.Close()
	}
	if err != nil {
		close(let)
		group.Wait()
		t.Fatalf("the commit turn stayed held while the landing waited on the device: %v", err)
	}
	fixture.git("commit", "--allow-empty", "-m", "another commit")
	moved = fixture.git("rev-parse", "HEAD")
	close(let)
	group.Wait()
	landing = <-landed
	return fixture, moved, log.String(), landing
}

// TestALandingWaitingOnTheDeviceGivesUpItsCommitTurn holds a landing beside a run to waiting only for the device: while
// it waits, the repository's commit turn is free for a commit that needs no lane. That commit moves the trunk the
// landing's checks would pass on, so the landing refuses, publishes nothing and leaves the trunk as the other commit
// left it.
func TestALandingWaitingOnTheDeviceGivesUpItsCommitTurn(t *testing.T) {
	t.Parallel()
	fixture, moved, _, err := landBesideACommit(t, testcheck.MachineName("commit-turn-device"))
	if err == nil || !strings.Contains(err.Error(), "while this waited for the device") {
		t.Fatalf("a landing whose trunk moved during the wait = %v, want it refused", err)
	}
	if head := fixture.git("rev-parse", "HEAD"); head != moved {
		t.Fatalf("the refused landing moved the trunk to %s from %s", head, moved)
	}
}

// TestALandingWaitsForALaneTurnAnotherProcessHolds holds the tests beside a run to a run's lane turn: held by another
// process, the landing waits for it and says so. Held in the test's own process, the landing rode it and went on at
// once, and the commit its test made "during the wait" raced the landing's taking its commit turn back (admission-words
// was refused on 2026-11-13 by TestALandingWaitingOnTheDeviceGivesUpItsCommitTurn).
func TestALandingWaitsForALaneTurnAnotherProcessHolds(t *testing.T) {
	t.Parallel()
	_, _, said, _ := landBesideACommit(t, testcheck.MachineName("commit-turn-waits"))
	if !strings.Contains(said, "waits for the turn") {
		t.Fatalf("the landing said no wait for the lane turn another process held:\n%s", said)
	}
}

// TestALandingTakesItsCommitTurnBackOnceTheCardIsItsOwn holds the commit turn's release to the card's wait alone: a
// commit made while the landing waited refuses it as the card's turn becomes its own, before a stage that runs tests
// starts. On 2026-11-12 the landing had given the commit turn up for its whole run, and a commit another session made
// 30 minutes into process-identity/start's checks refused it after its lanes.
func TestALandingTakesItsCommitTurnBackOnceTheCardIsItsOwn(t *testing.T) {
	t.Parallel()
	_, _, said, err := landBesideACommit(t, testcheck.MachineName("commit-turn-back"))
	if err == nil || !strings.Contains(err.Error(), "card turn: land: ") || !strings.Contains(err.Error(), "while this waited for the device") {
		t.Fatalf("a landing whose trunk moved during its card wait = %v, want it refused at the card's turn", err)
	}
	for _, stage := range []string{"lanes"} {
		if strings.Contains(said, ": "+stage+"\n") {
			t.Fatalf("the landing ran its %s stage before refusing:\n%s", stage, said)
		}
	}
}
