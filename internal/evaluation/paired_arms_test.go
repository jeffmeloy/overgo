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
