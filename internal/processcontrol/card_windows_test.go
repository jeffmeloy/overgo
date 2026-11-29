//go:build windows

package processcontrol

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// cardProbe is one process's part of TestRunsWhosePeaksFitShareTheCard: it takes the card named for a card of the
// capacity given, says so, and answers its parent's lines; as a child (Ride) it says whether it rode its holder's
// place or had to wait.
type cardProbe struct {
	Name     string
	Capacity uint64
	Ride     bool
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
		return slices.Contains([]string{"OVERGO_BACKGROUND", CardClaimEnvironment, cardProbeEnvironment}, name) || !probe.Ride && name == TurnEnvironment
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
			if err == nil {
				err = release()
			}
			said <- map[bool]string{true: "rode", false: fmt.Sprint(err)}[err == nil]
		}()
		fmt.Println(<-said)
		return
	}
	release := testcheck.Must(TakeCard(probe.Name, probe.Capacity, "a card probe", os.Stdout))(t)
	fmt.Println("taken")
	input := bufio.NewScanner(os.Stdin)
	for input.Scan() {
		switch input.Text() {
		case "child":
			child := cardCommand(t, cardProbe{Name: probe.Name, Capacity: probe.Capacity, Ride: true})
			child.Stderr = os.Stderr
			said, _, _ := strings.Cut(string(testcheck.Must(child.Output())(t)), "\n")
			fmt.Println("child " + strings.TrimSpace(said))
		case "give":
			testcheck.NoError(t, release())
			fmt.Println("given")
		case "waited":
			fmt.Println("waited", testcheck.Must(TurnWaited())(t))
		}
	}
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
	command := cardCommand(t, cardProbe{Name: name, Capacity: capacity}, settings...)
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
		if strings.Contains(taker.lines.Text(), want) {
			return before
		}
		before = append(before, taker.lines.Text())
	}
	taker.t.Fatalf("the probe ended without a line that holds %q, having said %q", want, before)
	return nil
}

// says sends the probe a line.
func (taker *cardTaker) says(line string) {
	taker.t.Helper()
	testcheck.Must(io.WriteString(taker.input, line+"\n"))(taker.t)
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
	card := CardTurnPrefix + "test-shared-" + strconv.Itoa(os.Getpid())

	// Two quarters at once, and a child of the first rides its place.
	first, second := takeCard(t, card, capacity, quarter), takeCard(t, card, capacity, quarter)
	first.until("taken")
	second.until("taken")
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
	turn := CardTurnPrefix + "test-alone-" + strconv.Itoa(os.Getpid())
	holder := takeCard(t, turn, capacity)
	holder.until("taken")
	waiter := takeCard(t, turn, capacity)
	waiter.until("waits for the turn " + turn)
	holder.says("give")
	holder.until("given")
	waiter.until("taken")
}
