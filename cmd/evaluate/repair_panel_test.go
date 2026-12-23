package main

import (
	"cmp"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/verifycmd"
)

// TestThePanelsScorableRepairsAreFrozen holds the frozen panel to its rule, by its own reading of the rule and of the
// fresh freeze it stands on. Every rank of the first wave stands once, in order, as a scorable repair with the
// control that admitted it or as a refusal under a counted class. Its exposure is what the rank has been shown: a
// spent set's, a fresh stage's, or none. The 24 fresh repairs and the 13 ranks their freeze refused stand unchanged.
// A scorable repair's neighbor is no test its checks run, its base stands at no other rank, and its control ran inside
// the budget. The counts are the search's denominators, and they are pinned here so that none moves unseen.
func TestThePanelsScorableRepairsAreFrozen(t *testing.T) {
	const rule = "wave 1, every rank in order; the 24 fresh repairs and the 13 ranks their freeze refused stand as frozen; a spent rank keeps the neighbor its attempts ran with, and any other rank takes the fresh freeze's neighbor rule; a rank outside the fresh freeze is scorable where its base fails each check by assertion and its known repair passes the checks and the neighbor in the sandbox inside one budget, and is refused under its class otherwise"
	classes := []string{"a check the judge cannot read", "a new directory", "a deleted file", "over the budget", "a known repair that fails in the sandbox", "no neighbor",
		"no scope the judge assigns", "a base that does not fail by assertion"}
	var panel struct {
		Panel, Rule  string
		Wave         int
		Budget       time.Duration
		Shows, Hints string
		Repairs      []struct {
			Rank          int
			Exposure      string
			Case          *presenceCase
			Undo, Streams []string
			Judge         time.Duration
			Refused, Why  string
		}
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_panel.json", &panel))
	fresh := testcheck.Must(frozenRepairs())(t)
	if panel.Panel != presencePanel || panel.Rule != rule || panel.Wave != 1 || panel.Budget != fresh.Budget || panel.Shows != "tests" || !strings.Contains(panel.Hints, "nothing from the known repair") {
		t.Fatalf("the panel was frozen under another rule, budget or level: wave %d at %v, showing %q", panel.Wave, panel.Budget, panel.Shows)
	}
	if len(panel.Repairs) != 92 {
		t.Fatalf("the panel holds %d of the wave's 92 ranks", len(panel.Repairs))
	}
	exposure := map[int]string{}
	for i, pin := range presencePins {
		exposure[pin.Rank], exposure[(2*i+1)*92/24] = "spent", "spent"
	}
	for _, control := range fresh.Cases {
		exposure[control.Rank] = [...]string{"", "fresh stage one", "fresh stage two"}[control.Stage]
	}
	scorable, refused, bases := map[string]int{}, map[string]int{}, map[string]int{}
	for i, r := range panel.Repairs {
		if want := cmp.Or(exposure[i], "unseen"); r.Rank != i || r.Exposure != want {
			t.Fatalf("place %d holds rank %d as %q; want rank %d as %q", i, r.Rank, r.Exposure, i, want)
		}
		if r.Case == nil {
			if !slices.Contains(classes, r.Refused) || r.Why == "" || len(r.Undo)+len(r.Streams) > 0 {
				t.Fatalf("rank %d is refused as %q for %q", i, r.Refused, r.Why)
			}
			refused[r.Exposure+": "+r.Refused]++
			continue
		}
		c := *r.Case
		if r.Refused != "" || c.Base == "" || len(c.Checks) == 0 || len(c.Paths) == 0 || len(r.Undo) != len(c.Checks) || len(r.Streams) == 0 || r.Judge <= 0 || r.Judge >= panel.Budget {
			t.Fatalf("rank %d is scorable without a control inside the budget: %v over %d streams", i, r.Judge, len(r.Streams))
		}
		if at, held := bases[c.Base]; held {
			t.Fatalf("ranks %d and %d repair the same base %s", at, i, c.Base)
		}
		bases[c.Base] = i
		neighbor := testcheck.Must(verifycmd.ParseVerify(c.Neighbor))(t)
		if len(neighbor.Segments) != 1 || neighbor.Segments[0].Target == nil || len(neighbor.Segments[0].Target.Names) != 1 {
			t.Fatalf("rank %d's neighbor is no one named test: %s", i, c.Neighbor)
		}
		for _, check := range c.Checks {
			for _, seg := range testcheck.Must(verifycmd.ParseVerify(check))(t).Segments {
				if seg.Target != nil && seg.Target.RunsTest(neighbor.Segments[0].Target.Names[0]) && slices.Equal(seg.Packages, neighbor.Segments[0].Packages) {
					t.Fatalf("rank %d's neighbor %s is a test its own check runs", i, c.Neighbor)
				}
			}
		}
		scorable[r.Exposure]++
	}
	for _, control := range fresh.Cases {
		r := panel.Repairs[control.Rank]
		if r.Case == nil || !reflect.DeepEqual(*r.Case, control.Case) || !slices.Equal(r.Undo, control.Undo) || !slices.Equal(r.Streams, control.Streams) || r.Judge != control.Judge {
			t.Fatalf("rank %d is not the fresh repair frozen there", control.Rank)
		}
	}
	for _, refusal := range fresh.Refused {
		if r := panel.Repairs[refusal.Rank]; r.Case != nil || r.Why != refusal.Why {
			t.Fatalf("rank %d is not the refusal the fresh freeze made there", refusal.Rank)
		}
	}
	// 73 of the wave's 92 ranks are scorable, and 37 of them have been shown to no worker. Each refused rank had been
	// shown to none either: a rank the judge could not score was never run.
	wantScorable := map[string]int{"spent": 24, "fresh stage one": 12, "fresh stage two": 12, "unseen": 25}
	wantRefused := map[string]int{"unseen: a base that does not fail by assertion": 5, "unseen: a check the judge cannot read": 4, "unseen: a deleted file": 1,
		"unseen: a known repair that fails in the sandbox": 6, "unseen: a new directory": 3}
	if !reflect.DeepEqual(scorable, wantScorable) || !reflect.DeepEqual(refused, wantRefused) {
		t.Fatalf("the panel counts scorable %v and refused %v; frozen as %v and %v", scorable, refused, wantScorable, wantRefused)
	}
}
