package repoanalysis

import (
	"fmt"
	"go/parser"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// numberClasses are the census's places in the order it reports them.
var numberClasses = []string{numberTimer, numberElapsed, numberWindow, numberDuration, numberCap, numberFlag, numberThreshold, numberTolerance}

// liveDecidingNumbers is the census of the checkout, read once for every test that judges it.
var liveDecidingNumbers = sync.OnceValues(func() ([]decidingNumber, error) {
	snapshot, err := liveTree()
	if err != nil {
		return nil, err
	}
	return decidingNumbers(snapshot, "overgo")
})

// unboundDefinitions are the numbers of the snapshot's definitions packages that no test function of their package
// reads, as "dir.Name": a constant whose value has no provenance of its own (a zero, a one or a string needs none)
// held unbound in a definitions package is a number renamed, not a definition.
func unboundDefinitions(snapshot gosyntax.Snapshot, module string) ([]string, error) {
	census, _, err := readNumberCensus(snapshot, module)
	if err != nil {
		return nil, err
	}
	var unbound []string
	for dir, definitions := range census.definitions {
		for name, named := range census.packages[dir] {
			key := layoutKey(dir, name)
			if !definitions || !named.constant || named.file.test || named.value == nil || census.bound[key] || census.decided[key] {
				continue
			}
			if reading := census.follow(named.value, func() numberReading { return census.read(named.file, named.value) }); len(reading.unproven()) > 0 {
				unbound = append(unbound, layoutKey(dir, name))
			}
		}
	}
	slices.Sort(unbound)
	return unbound, nil
}

// TestNoFixedTimers holds the owner's rule that no wait is bound to a duration the source fixes, the census's timer
// place (decidingNumbers): a literal, a unit, a constant and a variable initialised from those are fixed, a constant a
// sibling file declares included, and parameters, fields and flags are the caller's declaration; a duration under a
// testing/synctest bubble advances a simulated clock and is no wall wait; and the whole tree holds no fixed timer, old
// or new.
func TestNoFixedTimers(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, content string) {
		testcheck.WriteTextFile(t, root, name, content)
	}
	write("fixed.go", `package probe
import ("context"; "time")
const settle = 2 * time.Minute
var grace = 15 * time.Second
func Fixed(ctx context.Context) {
	_, cancel := context.WithTimeout(ctx, 5*time.Second)
	cancel()
	_, cancel = context.WithTimeoutCause(ctx, settle, nil)
	cancel()
	time.Sleep(grace)
	<-time.After(time.Duration(3) * time.Millisecond)
	_ = time.Tick(time.Millisecond)
	time.Sleep(sharedBudget)
	_ = time.NewTimer(sharedRetry)
}
`)
	write("shared.go", `package probe
import "time"
const sharedBudget = 10 * time.Minute
var sharedRetry = sharedBudget / 100
`)
	write("bubble_test.go", `package probe
import ("testing"; "testing/synctest"; "time")
func TestBubble(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		time.Sleep(time.Second)
		<-time.After(time.Minute)
	})
}
`)
	write("declared.go", `package probe
import ("context"; "flag"; "time")
type options struct{ Budget time.Duration }
var budgetFlag = flag.Duration("budget", 0, "")
func Declared(ctx context.Context, budget time.Duration, o options) {
	_, cancel := context.WithTimeout(ctx, budget)
	cancel()
	_, cancel = context.WithTimeoutCause(ctx, o.Budget, nil)
	cancel()
	_, cancel = context.WithTimeout(ctx, *budgetFlag)
	cancel()
	derived := budget / 2
	time.Sleep(derived)
}
`)
	snapshot := testcheck.Must(gosyntax.DiscoverGo(root, "."))(t)
	var timers []string
	for _, number := range testcheck.Must(decidingNumbers(snapshot, "overgo"))(t) {
		timers = append(timers, number.class+" "+number.file+" "+number.function)
	}
	if want := slices.Repeat([]string{"timer fixed.go Fixed"}, 7); !slices.Equal(timers, want) {
		t.Fatalf("the fixture's fixed numbers = %q, want the seven waits of Fixed", timers)
	}
	for _, number := range testcheck.Must(liveDecidingNumbers())(t) {
		if number.class == numberTimer {
			t.Error(numberRefusal(number))
		}
	}
}

// numberFixture is a module whose places each hold a number of one provenance, a line holding one without saying
// where it comes from marked "// want <place>". internal/extent declares only constants, a definitions package whose
// test binds its constant, and internal/layout declares a function beside its constants. internal/wire declares a format's width beside an exported
// timeout, threshold and retry count: its code lays an array out by the width alone, so only the width is a definition,
// and neither its tests' arrays, an array a sum of a constant lays out nor a constant local to a function makes one.
var numberFixture = map[string]string{
	"internal/wire/wire.go": `package wire

import "time"

const (
	HeaderBytes = 8
	Timeout     = 30 * time.Second
	MatchFloor  = 0.8
	Retries     = 4
)

type header [HeaderBytes]byte

type ring [Retries + 1]int

func Header() header { return header{} }
`,
	"internal/wire/wire_test.go": `package wire

var laidOutByATest [Retries]byte
`,
	"internal/extent/extent.go": `package extent

const Triple = 3
`,
	"internal/extent/extent_test.go": `package extent

import "testing"

func TestTripleIsThree(t *testing.T) {
	if Triple != len([...]int{1, 2, 3}) {
		t.Fatal(Triple)
	}
}
`,
	"internal/layout/layout.go": `package layout

import "time"

const (
	Width = 4
	Wait  = 3 * time.Second
)

func Size() int { return Width }
`,
	"internal/probe/limits.go": `package probe

import "time"

const sharedLimit = 20 * time.Second
`,
	"internal/probe/places.go": `package probe

import (
	"context"
	"flag"
	"math"
	"net/http"
	"time"
	"unsafe"

	"overgo/internal/extent"
	"overgo/internal/layout"
	"overgo/internal/wire"
)

const patience = 2 * time.Second

const copiedFloor = wire.MatchFloor

const maxAttempts = 5

var grace = 15 * time.Second

var (
	attempts = flag.Int("attempts", 3, "tries") // want flag_default
	seeds    = flag.Int("seeds", 0, "none by default")
	layer    = flag.Int("layer", -1, "the middle one by default")
	waitFlag = flag.Duration("wait", 0, "none by default")
)

type record struct {
	Wall time.Duration
	Cost int64
}

func readRecord(path string) record { return record{} }

func decided(id string) time.Duration { return readRecord(id).Wall }

func patienceFor() time.Duration { return 5 * time.Second } // want duration

func costOf(kind string) time.Duration {
	if kind == "" {
		return 6 * time.Hour // want duration
	}
	return readRecord(kind).Wall
}

func elapsedPlaces(start, last time.Time, budget time.Duration, r record) {
	_ = time.Since(start) > 2*time.Second        // want elapsed
	_ = time.Since(start) > patience             // want elapsed
	_ = time.Since(start) > sharedLimit          // want elapsed
	_ = time.Since(start) > grace                // want elapsed
	_ = time.Since(start) > patienceFor()        // want elapsed
	_ = time.Since(start) > time.Minute          // want elapsed
	_ = time.Since(start) > layout.Wait          // want elapsed
	_ = time.Since(start) > extent.Triple*time.Second // want elapsed
	_ = time.Until(start) < time.Duration(math.MaxInt64)
	_ = time.Since(start) > budget/2
	_ = time.Since(start) > r.Wall
	_ = time.Since(start) > *waitFlag
	_ = time.Since(start) > readRecord("wall.json").Wall
	_ = time.Since(start) > decided("doorbell-patience")
	if gap := start.Sub(last); gap > time.Hour { // want elapsed
		return
	}
	waited := time.Since(start)
	_ = waited >= patience // want elapsed
}

func otherPlaces(ctx context.Context, start time.Time, budget time.Duration, r record, items []int, try func() bool) {
	time.Sleep(time.Second) // want timer
	time.Sleep(0)
	since := start.Add(-24 * time.Hour) // want window
	_ = start.AddDate(0, 0, -7)          // want window
	_ = since.Add(budget)
	client := &http.Client{Timeout: 30 * time.Second} // want duration
	_ = client
	r.Cost = int64(patience) // want duration
	_ = float64(budget) / float64(time.Millisecond)
	for attempt := 0; attempt < 3; attempt++ { // want cap
		if try() {
			return
		}
	}
	calls := 0
	for {
		calls++
		if calls > 40 { // want cap
			break
		}
	}
	for range maxAttempts { // want cap
		if try() {
			break
		}
	}
	for range layout.Width { // want cap
		if try() {
			break
		}
	}
	for range extent.Triple {
		if try() {
			break
		}
	}
	sum := 0
	for range unsafe.Sizeof(sum) {
		if try() {
			break
		}
	}
	for channel := 0; channel < 3; channel++ {
		sum += channel
	}
	for attempt := 0; attempt < 4; attempt++ {
		switch {
		case try():
			break
		}
	}
	for index := 0; index < len(items); index++ {
		if try() {
			return
		}
	}
	score := float64(sum) / float64(len(items))
	_ = score > 0.8 // want threshold
	_ = score > 1.0
	_ = score > math.SmallestNonzeroFloat64
	_ = score > 0
	for range wire.HeaderBytes {
		if try() {
			break
		}
	}
	for range wire.Retries { // want cap
		if try() {
			break
		}
	}
	const local = 6
	var buffer [local]byte
	for range local { // want cap
		if try() {
			break
		}
	}
	_ = buffer
	time.Sleep(wire.Timeout)     // want timer
	_ = score > wire.MatchFloor  // want threshold
	_ = score > copiedFloor      // want threshold
}
`,
	"internal/probe/places_test.go": `package probe

import (
	"math"
	"testing"
	"testing/synctest"
	"time"
)

const tolerance = 0.03

func TestPlaces(t *testing.T) {
	t.Parallel()
	got, want, start := math.Pi, 3.14, time.Now()
	if math.Abs(got-want) > 1e-5 { // want tolerance
		t.Fatal(got)
	}
	if diff := math.Abs(got - want); diff > tolerance { // want tolerance
		t.Fatal(diff)
	}
	if diff := math.Abs(got - want); diff > 0 {
		t.Log(diff)
	}
	if time.Since(start) > 10*time.Second { // want elapsed
		t.Fatal("slow")
	}
	_ = start.Add(-2 * time.Hour)
	done := 0
	for range 200 { // want cap
		if done++; done > 1 {
			break
		}
	}
	synctest.Test(t, func(t *testing.T) { time.Sleep(time.Minute) })
	within(t, got, want, 1e-6) // want tolerance
	near(t, got, want, 2*tolerance) // want tolerance
	within(t, got, want, rounding(got))
	_ = normalized(got, 1e-6)
}

func within(t *testing.T, got, want, tolerance float64) {
	if math.Abs(got-want) > tolerance {
		t.Fatal(got)
	}
}

func near(t testing.TB, got, want, slack float64) { within(t, got, want, slack) }

func rounding(value float64) float64 { return math.Abs(value) * 0x1p-52 }

func normalized(value, epsilon float64) float64 {
	if value < epsilon {
		return epsilon
	}
	return value
}
`,
}

// TestEveryDecidingNumberSaysWhereItComesFrom holds that a number deciding behaviour says where it comes from where it
// is written (decidingNumbers): derived from an input (a parameter, a field, a flag, a computation over them), read
// from a record by the function that reads it (a measurement's or an owner's decision), or fixed by a definition
// (zero, iota, a constant of the language, the OS or a protocol, the compiler's sizes, a constant a package of
// constants alone declares and its tests bind, a width the module's code lays an array out by). A format's width stands beside an exported timeout,
// threshold and retry count, and a copy of the threshold, which stay without provenance. A timer, an elapsed duration's bound, a window, any other duration production code sets, a loop's
// cap, a numeric flag's default, a float threshold and a test's tolerance count; the whole tree's count of each is
// logged, falling as each class is derived or decided, and a change that adds one, or changes the number an old one
// reads, is refused. The fixture pins each place and each provenance, and a change it adds is refused at the place and
// where the number is written.
func TestEveryDecidingNumberSaysWhereItComesFrom(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	var want []string
	for name, source := range numberFixture {
		testcheck.WriteTextFile(t, root, name, source)
		for index, line := range strings.Split(source, "\n") {
			if _, class, marked := strings.Cut(line, "// want "); marked {
				want = append(want, fmt.Sprintf("%s:%d %s", name, index+1, class))
			}
		}
	}
	found := testcheck.Must(decidingNumbers(testcheck.Must(gosyntax.DiscoverGo(root, "internal"))(t), "overgo"))(t)
	var got []string
	for _, number := range found {
		got = append(got, fmt.Sprintf("%s:%d %s", number.file, number.line, number.class))
	}
	slices.Sort(got)
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Fatalf("the fixture's numbers without provenance:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}

	places := numberFixture["internal/probe/places.go"]
	lineOf := func(text string) int { return strings.Count(places[:strings.Index(places, text)], "\n") + 1 }
	added := addedLineSet{"internal/probe/places.go": {lines: map[int]bool{
		lineOf("const patience = 2 * time.Second"): true, lineOf("if calls > 40"): true,
	}}}
	refused := testcheck.Must(refusedNumbers(found, nil, added, gosyntax.Snapshot{}))(t)
	wantRefused := []string{
		fmt.Sprintf("internal/probe/places.go:%d: the elapsed number in elapsedPlaces", lineOf("time.Since(start) > patience ")),
		fmt.Sprintf("internal/probe/places.go:%d: the elapsed number in elapsedPlaces", lineOf("waited >= patience")),
		fmt.Sprintf("internal/probe/places.go:%d: the duration number in otherPlaces", lineOf("r.Cost = int64(patience)")),
		fmt.Sprintf("internal/probe/places.go:%d: the cap number in otherPlaces", lineOf("if calls > 40")),
	}
	if len(refused) != len(wantRefused) {
		t.Fatalf("a change to the patience constant and the calls cap refused %q, want the three readings of patience and the cap", refused)
	}
	for index, refusal := range refused {
		if !strings.HasPrefix(refusal, wantRefused[index]) || !strings.Contains(refusal, "written at internal/probe/places.go:") {
			t.Errorf("refusal %q, want %q and where its number is written", refusal, wantRefused[index])
		}
	}

	// A fold moves a number. Where the file held the added cap's value before, the change wrote none; where it held
	// two caps of another value, the added cap is new, however many the file lost.
	if refused := testcheck.Must(refusedNumbers(found, found, added, gosyntax.Snapshot{}))(t); len(refused) != len(wantRefused)-1 {
		t.Errorf("a cap the file held at that value before is refused %q, want the readings of patience alone", refused)
	}
	loosened := slices.Clone(found)
	cap := slices.IndexFunc(loosened, func(number decidingNumber) bool {
		return number.file == "internal/probe/places.go" && number.line == lineOf("if calls > 40")
	})
	loosened[cap].value = "4"
	if refused := testcheck.Must(refusedNumbers(found, append(loosened, loosened[cap]), added, gosyntax.Snapshot{}))(t); len(refused) != len(wantRefused) {
		t.Errorf("a cap of a value the file did not hold is refused %q, want it refused beside the readings of patience", refused)
	}

	// The value a moved number keeps is its expression: another spelling or a renamed variable is the same number,
	// another unit, operand order or sign is not (SQA-1003).
	for _, pair := range []struct {
		before, after string
		same          bool
	}{
		{"2e-3", "0.002", true},
		{"0.03 * max(analytic, finite)", "0.03 * max(a, (b))", true},
		{"2 * time.Millisecond", "2 * time.Hour", false},
		{"time.Millisecond", "time.Hour", false},
		{"1.0 / 1000.0", "1000.0 / 1.0", false},
		{"limit - 2", "limit + 2", false},
		{"2", "-2", false},
	} {
		before, after := writtenValue(testcheck.Must(parser.ParseExpr(pair.before))(t)), writtenValue(testcheck.Must(parser.ParseExpr(pair.after))(t))
		if (before == after) != pair.same {
			t.Errorf("%s reads as %q and %s as %q, want the same value %t", pair.before, before, pair.after, after, pair.same)
		}
	}

	live := testcheck.Must(liveDecidingNumbers())(t)
	for _, class := range numberClasses {
		count := 0
		for _, number := range live {
			if number.class == class {
				count++
			}
		}
		t.Logf("%snumber_without_provenance_%s=%d", testevidence.ShapeCountPrefix, class, count)
	}
	added = readAddedLines(t, checkoutRoot)
	var paths []string
	for _, number := range live {
		if added.has(number.file, number.line) && !added[number.file].all {
			paths = append(paths, "HEAD:"+number.file)
			for _, site := range number.written {
				if site.file != number.file && !added[site.file].all {
					paths = append(paths, "HEAD:"+site.file)
				}
			}
		}
	}
	slices.Sort(paths)
	before := map[string][]byte{}
	for name, data := range testcheck.Must(gitauthority.Objects(t.Context(), checkoutRoot, slices.Compact(paths)))(t) {
		before[strings.TrimPrefix(name, "HEAD:")] = data
	}
	base := testcheck.Must(gosyntax.Snapshot{}.Overlay(before))(t)
	for _, refusal := range testcheck.Must(refusedNumbers(live, testcheck.Must(decidingNumbers(base, "overgo"))(t), added, base))(t) {
		t.Error(refusal)
	}
}

// definitionFixture is a module whose definitions package, internal/units, declares five constants and binds two in
// its tests, each held in a comparison to what it states: Bound in a test function of the package, External in a test
// function of its external test package. Helper is read only by a helper of its tests, Elsewhere only by a test of
// another package and Logged only as a test's log says it, so none of them is bound, and a loop's cap reading any of
// them holds a number without provenance, marked "// want cap".
var definitionFixture = map[string]string{
	"internal/units/units.go": `package units

const (
	Bound     = 3
	External  = 5
	Helper    = 7
	Elsewhere = 9
	Logged    = 11
)
`,
	"internal/units/units_test.go": `package units

import "testing"

func TestBoundIsATriple(t *testing.T) {
	if Bound != len([...]int{1, 2, 3}) {
		t.Fatal(Bound)
	}
}

func helper() int { return Helper }

func TestLoggedIsSaid(t *testing.T) {
	t.Log(Logged)
}
`,
	"internal/units/external_test.go": `package units_test

import (
	"testing"

	"overgo/internal/units"
)

func TestExternalIsFive(t *testing.T) {
	if units.External != len("abcde") {
		t.Fatal(units.External)
	}
}
`,
	"internal/other/other_test.go": `package other

import (
	"testing"

	"overgo/internal/units"
)

func TestElsewhere(t *testing.T) {
	t.Log(units.Elsewhere)
}
`,
	"internal/probe/probe.go": `package probe

import "overgo/internal/units"

func Places(try func() bool) {
	for range units.Bound {
		if try() {
			break
		}
	}
	for range units.External {
		if try() {
			break
		}
	}
	for range units.Helper { // want cap
		if try() {
			break
		}
	}
	for range units.Elsewhere { // want cap
		if try() {
			break
		}
	}
	for range units.Logged { // want cap
		if try() {
			break
		}
	}
}
`,
}

// TestADefinitionIsBoundToWhatItStates holds that a package of constants alone defines a number only where a test
// function of that package binds the constant to what it states, as roundoff's test binds each unit roundoff to the
// gap above one: a constant a test of the package or of its external test package compares with the reference it
// states is a definition, and one read only by a test helper, by another package's test or in a log is a number
// renamed, its places without provenance (definitionFixture). The checkout's definitions packages hold no constant their tests leave unbound.
func TestADefinitionIsBoundToWhatItStates(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	var want []string
	for name, source := range definitionFixture {
		testcheck.WriteTextFile(t, root, name, source)
		for index, line := range strings.Split(source, "\n") {
			if _, class, marked := strings.Cut(line, "// want "); marked {
				want = append(want, fmt.Sprintf("%s:%d %s", name, index+1, class))
			}
		}
	}
	snapshot := testcheck.Must(gosyntax.DiscoverGo(root, "internal"))(t)
	var got []string
	for _, number := range testcheck.Must(decidingNumbers(snapshot, "overgo"))(t) {
		got = append(got, fmt.Sprintf("%s:%d %s", number.file, number.line, number.class))
	}
	slices.Sort(got)
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Errorf("the fixture's numbers without provenance:\n%s\nwant the places reading Helper, Elsewhere and Logged:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	if unbound := testcheck.Must(unboundDefinitions(snapshot, "overgo"))(t); !slices.Equal(unbound, []string{"internal/units.Elsewhere", "internal/units.Helper", "internal/units.Logged"}) {
		t.Errorf("the fixture's unbound definitions = %q, want Elsewhere, Helper and Logged", unbound)
	}
	for _, name := range testcheck.Must(unboundDefinitions(testcheck.Must(liveTree())(t), "overgo"))(t) {
		t.Errorf("%s: a definitions package's constant that no test function of its package binds to what it states; bind it there, or move it to the code that decides it", name)
	}
}

func TestUnchangedNumberUse(t *testing.T) {
	t.Parallel()
	const file = "internal/p/use.go"
	const constants = "internal/p/constants.go"
	snapshot := func(expr, limits string) gosyntax.Snapshot {
		return fixtureSnapshot(t, map[string]string{
			file:      "package p\nfunc test(x float64) bool { return " + expr + " }\n",
			constants: "package p\nconst limit = " + limits + "\nconst other = 0.6\n",
		})
	}
	base := snapshot("x > limit", "0.4")
	changed := addedLineSet{file: {lines: map[int]bool{2: true}}}
	for _, tc := range []struct {
		expr string
		want bool
	}{
		{"x >= limit", false},
		{"x > other", true},
		{"x > 0.8", true},
		{"x > limit || x < limit", true},
	} {
		err := checkNumbers(snapshot(tc.expr, "0.4"), base, gosyntax.Snapshot{}, changed)
		if (err != nil) != tc.want {
			t.Errorf("check %s: got %v, want refusal %t", tc.expr, err, tc.want)
		}
	}
	changed[constants] = fileAddedLines{lines: map[int]bool{2: true}}
	if err := checkNumbers(snapshot("x >= limit", "0.7"), base, gosyntax.Snapshot{}, changed); err == nil || !strings.Contains(err.Error(), constants+":2") {
		t.Errorf("edited declaration should be named, got %v", err)
	}
	multiple := snapshot("x > 0.7 ||\nx < 0.6", "0.4")
	err := checkNumbers(multiple, base, gosyntax.Snapshot{}, addedLineSet{file: {all: true}})
	if err == nil || !strings.HasPrefix(err.Error(), file+":2:") || !strings.Contains(err.Error(), file+":3:") || strings.Count(err.Error(), "take it from a definition") != 1 {
		t.Errorf("want both sites followed by one shared correction, got %v", err)
	}
}
