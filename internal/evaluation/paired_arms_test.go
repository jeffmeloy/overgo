package evaluation

import (
	"math"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

func TestPairedArmVerdictAndCost(t *testing.T) {
	t.Parallel()
	miss := ArmAttempt{OutputTokens: 4, ToolCalls: 2, Card: time.Second}
	hit := ArmAttempt{Solved: true, OutputTokens: 6, ToolCalls: 1, Card: 2 * time.Second}
	var tasks []PairedTask
	for i := range 6 {
		tasks = append(tasks, PairedTask{ID: strconv.Itoa(i), Group: strconv.Itoa(min(i, 4)), Reference: []ArmAttempt{miss}, Candidate: []ArmAttempt{miss, hit}})
	}
	read := func() ArmReading { return testcheck.Must(CompareArms("repair", "spent", tasks))(t) }
	got := read()
	if got.Power != SignPower(5) || got.Verdict != "gain" || got.GainTail != 1.0/32 || got.Wins != 6 {
		t.Fatalf("expected five independent gains from six tasks, got %+v", got)
	}
	if got.Reference.PerSolved != nil || got.Reference.OutputTokens != 24 || got.Candidate.Attempts != 12 || got.Candidate.Solved != 6 || got.Candidate.PerSolved == nil || *got.Candidate.PerSolved != (SolvedCost{OutputTokens: 10, ToolCalls: 3, CardSeconds: 3}) {
		t.Fatalf("failed attempts must be charged, zero solves have no rate: %+v", got)
	}
	tasks[0].Reference = []ArmAttempt{hit}
	tasks[1].Reference = []ArmAttempt{hit}
	tasks[1].Candidate = []ArmAttempt{miss}
	got = read()
	if !strings.Contains(got.Verdict, "minimum detectable") || got.Ties != 1 || got.Losses != 1 || got.Power.MDE <= 0 {
		t.Fatalf("unresolved reading needs a detection limit: %+v", got)
	}
	tasks = tasks[:4]
	if small := read(); small.Verdict != "inapplicable" || small.Power.Reason == "" {
		t.Fatalf("underpowered reading %+v", small)
	}
	if _, err := CompareArms("repair", "sealed", tasks); err == nil {
		t.Fatal("accepted sealed cases")
	}
	for _, invalid := range [][]ArmAttempt{nil, {{OutputTokens: -1}}, {{Card: math.MaxInt64}, miss}, {{ToolCalls: math.MaxInt}, miss}} {
		tasks[0].Candidate = invalid
		if _, err := CompareArms("repair", "spent", tasks); err == nil {
			t.Fatalf("accepted invalid charges %v", invalid)
		}
	}
	tasks[0] = tasks[1]
	if _, err := CompareArms("repair", "spent", tasks); err == nil {
		t.Fatal("accepted duplicate case")
	}
}

// A positive cross product means fewer card seconds per solve after the
// change. Flip whole groups, including every failed attempt, and recompute
// both denominators on every flip. No rounded times or per-case ratios.
func cheaperSolveTail(t *testing.T, tasks []PairedTask, reading ArmReading) float64 {
	t.Helper()
	a, b := reading.Reference, reading.Candidate
	if a.Solved == 0 || b.Solved == 0 {
		return 1
	}
	if a.Card > math.MaxInt64-b.Card || int64(a.Card+b.Card) > math.MaxInt64/int64(a.Solved+b.Solved) {
		t.Fatal("card time cross product overflows")
	}
	type change struct {
		card   int64
		solved int64
	}
	groups := map[string]change{}
	for _, q := range tasks {
		var before, after ArmCost
		testcheck.Must(before.charge(q.Reference))(t)
		testcheck.Must(after.charge(q.Candidate))(t)
		d := groups[q.Group]
		d.card += int64(after.Card - before.Card)
		d.solved += int64(after.Solved - before.Solved)
		groups[q.Group] = d
	}
	// BBH has 24 tasks and MMLU-Pro 14 subjects. Enumerate these exact
	// distributions without allocating an array indexed by nanoseconds.
	if len(groups) != reading.Power.Pairs || len(groups) > 24 {
		t.Fatal("unexpected comparison groups", len(groups))
	}
	var changes []change
	for _, d := range groups {
		changes = append(changes, d)
	}
	totalTime, totalSolved := int64(a.Card+b.Card), int64(a.Solved+b.Solved)
	cross := func(card, solved int64) int64 { return card*totalSolved - solved*totalTime }
	observed := cross(int64(a.Card), int64(a.Solved))
	var visit func(int, int64, int64) int
	visit = func(i int, card, solved int64) int {
		if i == len(changes) {
			if cross(card, solved) >= observed {
				return 1
			}
			return 0
		}
		d := changes[i]
		return visit(i+1, card, solved) + visit(i+1, card+d.card, solved+d.solved)
	}
	return math.Ldexp(float64(visit(0, int64(a.Card), int64(a.Solved))), -len(changes))
}

func TestGroupedCostCountsFailedAttempts(t *testing.T) {
	t.Parallel()
	hit := ArmAttempt{Solved: true, Card: time.Second}
	miss := ArmAttempt{Card: time.Second}
	var tasks []PairedTask
	for i := range 10 {
		tasks = append(tasks, PairedTask{ID: strconv.Itoa(i), Group: strconv.Itoa(i / 2), Reference: []ArmAttempt{miss, hit}, Candidate: []ArmAttempt{hit}})
	}
	check := func(want float64) {
		r := testcheck.Must(CompareArms("cost", "comparison", tasks))(t)
		if got := cheaperSolveTail(t, tasks, r); got != want {
			t.Fatalf("grouped cost tail %g, want %g", got, want)
		}
	}
	check(1.0 / 32)
	// Equal time, four groups gaining one solve and one losing one.
	// Five assignments tie the observed gain and one improves it.
	for i := range tasks {
		tasks[i].Reference = []ArmAttempt{hit}
		if i%2 == 0 {
			tasks[i].Reference = []ArmAttempt{miss}
		}
	}
	tasks[0].Reference, tasks[0].Candidate = []ArmAttempt{hit}, []ArmAttempt{miss}
	check(6.0 / 32)
	// The same cost per solve with different denominators. Moving the
	// successful and failed cases independently would break this tie.
	for i := range tasks {
		tasks[i].Reference = []ArmAttempt{hit}
		if i%2 == 0 {
			tasks[i].Reference = []ArmAttempt{miss}
		}
		tasks[i].Candidate = []ArmAttempt{miss, hit}
	}
	check(1)
	for i := range tasks {
		tasks[i].Reference = []ArmAttempt{miss}
	}
	check(1)
}
