package processcontrol

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// cardProbe is one process's part of the card's tests: it takes the card named for a card of the capacity given, says
// so, and answers its parent's lines; as a child (Ride) it says whether it rode its holder's place or had to wait,
// and whether it was let hold the bytes of the card's memory it was given to hold (Hold).
type cardProbe struct {
	Name     string
	Capacity uint64
	Ride     bool
	Hold     uint64
	// Share has the probe take the card as a holder does whose work runs in processes it starts (TakeCardShare).
	Share bool
	// LegacyTurn has the probe take only TakeTurn directly, simulating a pre-sharing holder.
	LegacyTurn bool
	Record     string
}

// heldSaid is what a probe says of holding bytes of the card's memory: that it holds them, or that it was refused
// them as a share is.
func heldSaid(name string, bytes uint64) string {
	switch err := HoldCardMemory(name, bytes); {
	case err == nil:
		return "held"
	case errors.Is(err, ErrCardShare):
		return "refused"
	default:
		return err.Error()
	}
}

// cardProbeEnvironment carries a card probe to a process of this test binary (TestCardProcess).
const cardProbeEnvironment = "OVERGO_TEST_CARD"

// cardCommand is a process of this test binary playing probe's part, with the card's settings as given and none of
// the turns this test's own run holds.
func cardCommand(t *testing.T, probe cardProbe, settings ...string) *exec.Cmd {
	t.Helper()
	command := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestCardProcess$", "-test.timeout=0")
	command.Env = append(slices.DeleteFunc(os.Environ(), func(entry string) bool {
		name, _, _ := strings.Cut(entry, "=")
		return slices.Contains([]string{"OVERGO_BACKGROUND", CardClaimEnvironment, cardProbeEnvironment}, name) || !probe.Ride && name == envsetting.TurnEnvironment
	}), cardProbeEnvironment+"="+string(testcheck.Must(json.Marshal(probe))(t)))
	command.Env = append(command.Env, settings...)
	return command
}

// TestCardProcess is a process of TestRunsWhosePeaksFitShareTheCard, and passes at once in any other run.
func TestCardProcess(t *testing.T) {
	encoded := os.Getenv(cardProbeEnvironment)
	if encoded == "" {
		return
	}
	var probe cardProbe
	testcheck.NoError(t, json.Unmarshal([]byte(encoded), &probe))
	if probe.Ride {
		// A child that would wait says so and ends, where it would otherwise wait for its own parent.
		said := make(chan string, 1)
		go func() {
			release, err := TakeCard(probe.Name, probe.Capacity, "a card probe's child", waitSaid(said))
			if err != nil {
				said <- err.Error()
				return
			}
			rode := "rode"
			if probe.Hold > 0 {
				rode += " " + heldSaid(probe.Name, probe.Hold)
			}
			if err := release(); err != nil {
				rode = err.Error()
			}
			said <- rode
		}()
		fmt.Println(<-said)
		return
	}
	take := func() (func() error, error) { return TakeCard(probe.Name, probe.Capacity, "a card probe", os.Stdout) }
	if probe.LegacyTurn {
		take = func() (func() error, error) { return TakeTurn(probe.Name, "a legacy card holder", os.Stdout) }
	} else if probe.Record != "" {
		take = func() (func() error, error) {
			release, _, err := (TurnRequest{Purpose: "a card probe", Output: os.Stdout}).holdCard(probe.Name, 0, leastParts, true, probe.Record)
			return release, err
		}
	} else if probe.Share {
		take = func() (func() error, error) {
			release, _, err := (TurnRequest{Purpose: "a card probe", Output: os.Stdout}).TakeCardShare(probe.Name)
			return release, err
		}
	}
	release := testcheck.Must(take())(t)
	defer func() { _ = release() }()
	fmt.Println("taken")
	input := bufio.NewScanner(os.Stdin)
	for input.Scan() {
		// A line's number, where it has one, is a count of gibibytes of the card's memory.
		said, count, _ := strings.Cut(input.Text(), " ")
		bytes := uint64(0)
		if count != "" {
			bytes = testcheck.Must(strconv.ParseUint(count, 10, 64))(t) << 30
		}
		switch said {
		case "child":
			child := cardCommand(t, cardProbe{Name: probe.Name, Capacity: probe.Capacity, Ride: true, Hold: bytes})
			child.Stderr = os.Stderr
			answered, _, _ := strings.Cut(string(testcheck.Must(child.Output())(t)), "\n")
			fmt.Println("child " + strings.TrimSpace(answered))
		case "hold":
			fmt.Println("hold " + count + " " + heldSaid(probe.Name, bytes))
		case "refused":
			fmt.Println("refused", testcheck.Must(CardRefused(probe.Name))(t))
		case "give":
			testcheck.NoError(t, release())
			fmt.Println("given")
		case "waited":
			fmt.Println("waited", testcheck.Must(TurnWaited())(t))
		}
	}
}

// TestCardUseFollowsTheOwner reads the actual membership of a simulated
// card. A nested take or a child riding the owner adds no second interval.
func TestCardUseFollowsTheOwner(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "activity.json")
	name := sharedCard(t, "activity")
	take := func() func() error {
		release, _, err := (TurnRequest{Output: io.Discard}).holdCard(name, 0, leastParts, true, path)
		testcheck.NoError(t, err)
		t.Cleanup(func() { testcheck.NoError(t, release()) })
		return release
	}
	read := func() CardUse {
		t.Helper()
		uses := testcheck.Must(readCardActivity(path, time.Now()))(t).Uses
		if len(uses) != 1 {
			t.Fatalf("want the owner's single interval, got %+v", uses)
		}
		return uses[0]
	}
	check, _, err := (TurnRequest{Output: io.Discard, Check: true}).holdCard(name, 0, cardUnits, false, path)
	testcheck.NoError(t, err)
	testcheck.NoError(t, check())
	if activity := testcheck.Must(readCardActivity(path, time.Now()))(t); !activity.Since.IsZero() {
		t.Fatalf("a check was recorded as other work: %+v", activity)
	}
	first, second := take(), take()
	testcheck.NoError(t, first())
	owner := read()
	if !testcheck.Must(owner.Active())(t) {
		t.Fatal("first release ended the nested hold")
	}
	wait := func(ctx context.Context) <-chan error {
		t.Helper()
		said := newSignalWriter()
		done := make(chan error, 1)
		go func() { done <- awaitCardRelease(ctx, path, said) }()
		select {
		case <-said.ch:
		case err := <-done:
			t.Fatalf("returned before observing a live owner: %v", err)
		}
		return done
	}
	ctx, cancel := context.WithCancel(t.Context())
	interrupted := wait(ctx)
	cancel()
	if err := <-interrupted; !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled wait: %v", err)
	}
	released := wait(t.Context())
	testcheck.NoError(t, second())
	testcheck.NoError(t, <-released)
	if ended := read(); !ended.Since.Equal(owner.Since) || ended.Released.Before(ended.Since) || testcheck.Must(owner.Active())(t) {
		t.Fatalf("owner did not release its original hold: %+v", ended)
	}
	// A pre-existing turn passed through the environment is the starter's place.
	parent := testcheck.Must(TakeTurn(name, "starter", io.Discard))(t)
	defer parent()
	ride := take()
	testcheck.NoError(t, ride())
	read()
	testcheck.NoError(t, parent())

	path = filepath.Join(t.TempDir(), "crash.json")
	child := cardCommand(t, cardProbe{Name: name, Record: path})
	input := testcheck.Must(child.StdinPipe())(t)
	defer input.Close()
	output := testcheck.Must(child.StdoutPipe())(t)
	testcheck.NoError(t, child.Start())
	if line := testcheck.Must(bufio.NewReader(output).ReadString('\n'))(t); line != "taken\n" {
		t.Fatalf("child: %q", line)
	}
	if use := read(); !testcheck.Must(use.Active())(t) {
		t.Fatalf("live owner: %+v", use)
	}
	killed := wait(t.Context())
	testcheck.NoError(t, child.Process.Kill())
	if err := child.Wait(); err == nil {
		t.Fatal("killed owner exited successfully")
	}
	testcheck.NoError(t, <-killed)
	testcheck.NoError(t, awaitCardRelease(t.Context(), path, io.Discard))
	if use := read(); testcheck.Must(use.Active())(t) || !use.Released.IsZero() {
		t.Fatalf("dead owner received an invented release or is still active: %+v", use)
	}
	if later := testcheck.Must(readCardActivity(path, time.Now().AddDate(0, 0, 2)))(t); len(later.Uses) != 0 {
		t.Fatalf("retained expired observations: %+v", later)
	}
}

// sharedCard names a card of this test's own (no manual share mark needed; sharing is dynamic).
func sharedCard(t *testing.T, label string) string {
	t.Helper()
	return CardTurnPrefix + testcheck.MachineName(label+"-"+t.Name())
}

// cardTaker is a running card probe: its input, and its output read a line at a time.
type cardTaker struct {
	t     *testing.T
	input io.WriteCloser
	lines *bufio.Scanner
}

// takeCard starts a probe that takes the card named, with the card's settings as given.
func takeCard(t *testing.T, name string, capacity uint64, settings ...string) *cardTaker {
	t.Helper()
	return startCard(t, cardProbe{Name: name, Capacity: capacity}, settings...)
}

// startCard starts a probe, with the card's settings as given.
func startCard(t *testing.T, probe cardProbe, settings ...string) *cardTaker {
	t.Helper()
	command := cardCommand(t, probe, settings...)
	input := testcheck.Must(command.StdinPipe())(t)
	output := testcheck.Must(command.StdoutPipe())(t)
	command.Stderr = os.Stderr
	testcheck.NoError(t, command.Start())
	t.Cleanup(func() { _ = input.Close(); _ = command.Wait() })
	return &cardTaker{t: t, input: input, lines: bufio.NewScanner(output)}
}

// until reads the probe's lines up to the first that holds want, and answers the lines before it.
func (taker *cardTaker) until(want string) []string {
	taker.t.Helper()
	var before []string
	for taker.lines.Scan() {
		line := taker.lines.Text()
		if strings.Contains(line, want) {
			return before
		}
		before = append(before, line)
	}
	taker.t.Fatalf("the probe ended without a line that holds %q, having said %q", want, before)
	return nil
}

// untilTakenNoWait reads until "taken" and fails immediately if the probe reports waiting.
func (taker *cardTaker) untilTakenNoWait() {
	taker.t.Helper()
	for taker.lines.Scan() {
		line := taker.lines.Text()
		if strings.Contains(line, "taken") {
			return
		}
		if strings.Contains(line, "waits for") {
			taker.t.Fatalf("expected taken without waiting, got %q", line)
		}
	}
	taker.t.Fatal("the probe ended without taken")
}

// says sends the probe a line.
func (taker *cardTaker) says(line string) {
	taker.t.Helper()
	testcheck.Must(io.WriteString(taker.input, line+"\n"))(taker.t)
}

// asked sends the probe a line and answers the next line it says.
func (taker *cardTaker) asked(line string) string {
	taker.t.Helper()
	taker.says(line)
	if !taker.lines.Scan() {
		taker.t.Fatalf("the probe ended without an answer to %q", line)
	}
	return taker.lines.Text()
}

// TestRunsWhosePeaksFitShareTheCard holds the sharing of a card between runs whose memory fits (card-shared/do), a
// process for each run and no clock: each wait is read from the line its taker says before it waits. Two runs that
// each claim a quarter of the card hold it at once, and a child of one rides its place. A
// run that claims most of what is left waits for parts, which a holder of a share reads as a run waiting (as an idle
// served model reads it, to give the card back), and holds the card beside the second once the first gives its own
// back. A run that states no claim waits for every share and holds the card alone, and a share that comes
// after it waits for the turn it holds, and takes the card once it gives it back. Two runs that state no claim hold
// the card one after the other, as every taker of the card's turn did. The parts a claim needs are its whole parts
// and one to spare, and every part where it is none, leaves none, or is of a card of no known size.
func TestRunsWhosePeaksFitShareTheCard(t *testing.T) {
	t.Parallel()
	const capacity = 48 << 30
	for claim, want := range map[uint64]int{0: cardUnits, 1 << 30: 2, 3 << 29: 3, 12 << 30: 13, 30 << 30: 31, 46 << 30: 47, 47 << 30: cardUnits, 100 << 30: cardUnits} {
		if got := cardNeed(claim, capacity); got != want {
			t.Errorf("a claim of %d bytes of a card of %d needs %d parts, want %d", claim, uint64(capacity), got, want)
		}
	}
	if got := cardNeed(1<<30, 0); got != cardUnits {
		t.Errorf("a claim on a card of no known size needs %d parts, want all %d", got, cardUnits)
	}
	quarter, most := CardClaimEnvironment+"="+strconv.Itoa(12<<30), CardClaimEnvironment+"="+strconv.Itoa(30<<30)
	card := sharedCard(t, "shared")

	// Two quarters at once, and a child of the first rides its place.
	first := takeCard(t, card, capacity, quarter)
	first.until("taken")
	second := takeCard(t, card, capacity, quarter)
	second.untilTakenNoWait()
	first.says("child")
	first.until("child rode")
	second.says("waited")
	second.until("waited false")

	// A claim of most of the card waits for parts, and holds it beside the second once the first gives its own back.
	third := takeCard(t, card, capacity, most)
	third.until("waits for 31 of the 48 parts")
	// The second, which holds a share and no turn, reads that a run waits for parts.
	second.says("waited")
	second.until("waited true")
	first.says("give")
	first.until("given")
	third.until("taken")

	// A run that states no claim waits for every share and holds the card alone; a share after it waits for its turn.
	alone := takeCard(t, card, capacity)
	alone.until("waits for 48 of the 48 parts")
	after := takeCard(t, card, capacity, quarter)
	after.until("waits for the turn " + card)
	second.says("give")
	second.until("given")
	third.says("give")
	third.until("given")
	alone.until("taken")
	alone.says("give")
	alone.until("given")
	after.until("taken")
	after.says("give")
	after.until("given")

	// Two runs that state no claim hold the card one after the other: the second waits for the turn.
	turn := CardTurnPrefix + testcheck.MachineName("alone-"+t.Name())
	holder := takeCard(t, turn, capacity)
	holder.until("taken")
	waiter := takeCard(t, turn, capacity)
	waiter.until("waits for the turn " + turn)
	holder.says("give")
	holder.until("given")
	waiter.until("taken")
}

// TestDynamicCardShareWithoutManualMark holds SQA-548: no manual switch governs card sharing.
// Runs whose claims fit share the card dynamically without any mark, an unshared run or a legacy
// holder holding TakeTurn without the parts protocol keeps the card alone while it runs, and
// ShareSetting states the least claim of two parts.
func TestDynamicCardShareWithoutManualMark(t *testing.T) {
	t.Parallel()
	const capacity = 48 << 30
	quarter := CardClaimEnvironment + "=" + strconv.Itoa(12<<30)
	card := sharedCard(t, "dynamic")

	// Two shareable runs share dynamically with no manual mark.
	first := takeCard(t, card, capacity, quarter)
	first.until("taken")
	second := takeCard(t, card, capacity, ShareSetting())
	second.untilTakenNoWait()
	first.says("give")
	first.until("given")
	second.says("give")
	second.until("given")

	// A legacy holder holding TakeTurn directly keeps the card alone: shareable runs wait on the turn.
	legacy := startCard(t, cardProbe{Name: card, Capacity: capacity, LegacyTurn: true})
	legacy.until("taken")
	waitingClaim := takeCard(t, card, capacity, quarter)
	waitingClaim.until("waits for the turn " + card)
	waitingShare := startCard(t, cardProbe{Name: card, Capacity: capacity, Share: true})
	waitingShare.until("waits for the turn " + card)
	legacy.says("give")
	legacy.until("given")
	waitingClaim.until("taken")
	waitingShare.until("taken")
	waitingClaim.says("give")
	waitingClaim.until("given")
	waitingShare.says("give")
	waitingShare.until("given")

	if name, least, found := strings.Cut(ShareSetting(), "="); !found || name != CardClaimEnvironment || cardNeed(testcheck.Must(strconv.ParseUint(least, 10, 64))(t), capacity) != 2 {
		t.Errorf("the setting by which a process shares the card is %q, want the least claim, of two parts", ShareSetting())
	}
}

// TestAHolderReadsThatAProcessUnderItsShareWasRefused holds the share a holder takes for processes it starts
// (card-held/lanes), a process for each run and no clock. Such a holder holds the least of the card's parts, so a
// second run holds the card beside it, and a process it started holds its memory in parts of its own. A process
// refused memory under the share says so to its holder, which reads it once: the refusal is of memory another run
// held and says nothing of the work, so the holder runs the work again with the whole card. An exclusive holder
// (stating no claim) holds the whole card, a process it started is held to nothing, and it reads no refusal.
func TestAHolderReadsThatAProcessUnderItsShareWasRefused(t *testing.T) {
	t.Parallel()
	const capacity = 48 << 30
	card := sharedCard(t, "holder")
	holder := startCard(t, cardProbe{Name: card, Capacity: capacity, Share: true})
	holder.until("taken")
	beside := takeCard(t, card, capacity, CardClaimEnvironment+"="+strconv.Itoa(40<<30))
	beside.untilTakenNoWait()
	aloneCard := sharedCard(t, "holder-alone")
	alone := takeCard(t, aloneCard, capacity)
	alone.until("taken")
	for _, step := range []struct {
		taker       *cardTaker
		asked, want string
	}{
		{holder, "refused", "refused false"},
		// The holder's two parts are credited to its child and 5 more are free beside the 41 held elsewhere:
		// a process it started holds 5 GiB (6 parts = holder's 2 + 4 free), while 8 GiB (9 parts) is refused.
		{holder, "child 5", "child rode held"},
		{holder, "refused", "refused false"},
		{holder, "child 8", "child rode refused"},
		// The refusal is read once.
		{holder, "refused", "refused true"},
		{holder, "refused", "refused false"},
		// Once the other run leaves, the idle card gives a child of TakeCardShare all 48 parts (SQA-626).
		{beside, "give", "given"},
		{holder, "child 47", "child rode held"},
		{holder, "refused", "refused false"},
		// Exclusive holder (no claim): has the whole card, nothing under it is refused, and no second run holds it beside.
		{alone, "child 47", "child rode held"},
		{alone, "refused", "refused false"},
	} {
		if got := step.taker.asked(step.asked); got != step.want {
			t.Fatalf("a probe asked %q answered %q, want %q", step.asked, got, step.want)
		}
	}
	second := takeCard(t, aloneCard, capacity, ShareSetting())
	second.until("waits for the turn")
	alone.says("give")
	alone.until("given")
	second.until("taken")
}

// TestAShareGrowsByFreePartsOrIsRefused holds a process that shares the card to the parts it holds (card-held/grow), a
// process for each run and no clock: each probe answers at once whether it was let hold a count of gibibytes of a
// card of 48, whose parts are a gibibyte each. A share holds memory within the parts its claim took, and past them
// takes parts that are free; a process it started holds memory in parts of its own, and is refused more than are
// free; a share is refused memory whose parts another holds and takes none of those that were free, keeps what it
// reached, and takes the parts another gives back. A holder of the whole card and a process it started are held to
// nothing.
func TestAShareGrowsByFreePartsOrIsRefused(t *testing.T) {
	t.Parallel()
	const capacity = 48 << 30
	claim := func(gibibytes int) string { return CardClaimEnvironment + "=" + strconv.Itoa(gibibytes<<30) }
	card := sharedCard(t, "held")
	// A claim of 12 holds 13 parts and one of 30 holds 31, which leaves 4 of the card's 48 free.
	small := takeCard(t, card, capacity, claim(12))
	small.until("taken")
	large := takeCard(t, card, capacity, claim(30))
	large.untilTakenNoWait()
	alone := takeCard(t, sharedCard(t, "held-alone"), capacity)
	alone.until("taken")
	for _, step := range []struct {
		taker       *cardTaker
		asked, want string
	}{
		{small, "hold 10", "hold 10 held"},
		// A share refused takes none of the parts that were free: ten more than its 31 are not there, and the four
		// that are stay free for the other.
		{large, "hold 40", "hold 40 refused"},
		// Past its 13 parts the other takes two of the four.
		{small, "hold 14", "hold 14 held"},
		// A process the share started holds its memory in parts of its own: five are more than the two free.
		{small, "child 4", "child rode refused"},
		{small, "child 1", "child rode held"},
		// The child's end gave its parts back, and the share takes them: no part is free now.
		{small, "hold 16", "hold 16 held"},
		{small, "hold 17", "hold 17 refused"},
		{large, "hold 30", "hold 30 held"},
		{large, "hold 31", "hold 31 refused"},
		// What a share reached it can reach again, and it takes the parts another gives back.
		{small, "hold 16", "hold 16 held"},
		{large, "give", "given"},
		{small, "hold 40", "hold 40 held"},
		// The whole card's holder, and a process it started, are held to nothing.
		{alone, "hold 47", "hold 47 held"},
		{alone, "child 47", "child rode held"},
	} {
		if got := step.taker.asked(step.asked); got != step.want {
			t.Fatalf("a probe asked %q answered %q, want %q", step.asked, got, step.want)
		}
	}
}

// TestCardShareHoldsAndGrowsParts verifies cross-process card-part reservation and dynamic growth on Linux and Windows.
func TestCardShareHoldsAndGrowsParts(t *testing.T) {
	TestAShareGrowsByFreePartsOrIsRefused(t)
}

// TestCardShareRefusalReachesHolder verifies card-memory refusal signaling to the share holder on Linux and Windows.
func TestCardShareRefusalReachesHolder(t *testing.T) {
	TestAHolderReadsThatAProcessUnderItsShareWasRefused(t)
}

// TestAttemptEndsBeforeCardAdmission holds a commit attempt until the background lane reports waiting on it.
// A superseding commit must stop both shared admission and a whole-card retry before either takes the card.
func TestAttemptEndsBeforeCardAdmission(t *testing.T) {
	prefix := AttemptTurnPrefix + testcheck.MachineName("admission")
	t.Setenv(BackgroundEnvironment, prefix)
	testcheck.SetenvUnlogged(t, envsetting.TurnEnvironment, "")
	name := sharedCard(t, "admission")
	for _, share := range []bool{true, false} {
		attempt := startCard(t, cardProbe{Name: prefix + ":attempt", LegacyTurn: true})
		attempt.untilTakenNoWait()
		wait := make(waitSaid, 1)
		superseded := errors.New("newer commit")
		var due atomic.Bool
		request := TurnRequest{Purpose: "background lane", Output: wait, BeforeQueue: func() error {
			if due.Load() {
				return superseded
			}
			return nil
		}}
		ended := make(chan error, 1)
		go func() {
			var release func() error
			var err error
			if share {
				release, _, err = request.TakeCardShare(name)
			} else {
				release, err = request.TakeCard(name, 0)
			}
			if release != nil {
				err = errors.Join(err, release())
			}
			ended <- err
		}()
		select {
		case err := <-ended:
			t.Fatalf("admission ended before the attempt cleared: %v", err)
		case <-wait:
			due.Store(true)
			attempt.says("give")
			attempt.until("given")
		}
		if err := <-ended; !errors.Is(err, superseded) {
			t.Fatalf("share %t after attempt: got %v, want superseded", share, err)
		}
		due.Store(false)
		release, _, err := request.TakeCardShare(name)
		testcheck.NoError(t, err)
		testcheck.NoError(t, release())
	}
}
