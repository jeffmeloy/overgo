package landing

import (
	"encoding/json"
	"io"
	"os"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestDueReasonsAndDeviceHoldsReconcile(t *testing.T) {
	t.Parallel()
	for refusal, want := range map[string]string{
		"land: lanes: " + runtimeSetup + ": start failed":            "setup",
		"plan: " + plan.DispatchWithheld + " row/step to unassigned": "automation",
		"land: lanes: " + trunkRed:                                   "earlier failure",
		"land: lanes: no verdict":                                    "unknown",
	} {
		if got := refusalCause(Classify("row/step", refusal)); got != want {
			t.Errorf("%q attributed to %s, want %s", refusal, got, want)
		}
	}
	now := time.Now().Truncate(time.Second)
	repo := newHistoryRepo(t, now)
	began := now.Add(-time.Hour)
	repo.retestLog(
		RetestBeganLine(began, "0123456789ab", "0123456789ab"),
		"validate (pid 123) took the turn overgo-card-turn:GPU-fixture after 5m0s",
		"validate (pid 123) took the turn overgo-card-turn:GPU-fixture after invalid",
		"validate (pid 123) took the turn overgo-commit-attempt:fixture after 1m0s",
		RetestEndedLine(now, "0123456789ab", RetestYielded+"newer commit", time.Hour),
	)
	day := testcheck.Must(DayDelivery(t.Context(), repo.root, now, ""))(t)
	var kept struct {
		Holds struct {
			Wait time.Duration `json:"lane_wait_ns"`
		} `json:"device_holds"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(day))(t), &kept))
	if kept.Holds.Wait != 5*time.Minute || day.DeviceHolds.UnknownWaits != 1 || day.History.Retests["yielded"] != 1 || day.History.EmptyHours != 1 {
		t.Fatalf("yielded sweep recorded %+v, %v, %g hours without verdict, want 5 minutes queuing within one yielded hour", kept.Holds, day.History.Retests, day.History.EmptyHours)
	}

	name := processcontrol.CardTurnPrefix + testcheck.MachineName("activity")
	release := testcheck.Must(processcontrol.TakeCard(name, 0, "a live owner", io.Discard))(t)
	defer release()
	start, ok := processcontrol.ProcessStart(os.Getpid())
	if !ok {
		t.Fatal("cannot identify the owner")
	}
	ago := func(minutes int) time.Time { return now.Add(-time.Duration(minutes) * time.Minute) }
	activity := processcontrol.CardActivity{Since: ago(180), Uses: []processcontrol.CardUse{
		{Since: ago(90), Released: ago(55)},
		{Since: ago(150), Released: ago(80)},
		{Since: ago(5), Card: name, Process: os.Getpid(), Start: start},
		{Since: ago(40), Card: name, Process: os.Getpid(), Start: start + 1},
		{Since: ago(50), Released: ago(51)},
	}}
	var holds DeviceHolds
	holds.reconcile(ago(120), now, []span{{began, now}, {ago(110), ago(100)}}, activity)
	// Two overlapping releases cover 65 minutes in the window. The live owner
	// adds five. Ten minutes overlapped the gate and ten the yielded sweep.
	if holds.Wall != 70*time.Minute || holds.OtherwiseIdle != 50*time.Minute ||
		len(holds.Active) != 1 || holds.Released != 2 || holds.Unknown != 2 ||
		!strings.Contains(holds.String(), "2 unknown releases") {
		t.Fatalf("overlapping owners, stale PID and invalid release: %+v", holds)
	}
}
