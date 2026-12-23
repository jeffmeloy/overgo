package main

import (
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/verifycmd"
)

// TestFreshRepairsAreFrozenByTheirRule replays the rule that places the worker's 24 fresh repairs, by its own
// reading of it, and holds the frozen document to it: every repair is the rank the rule places once the refused
// ranks are known, none was spent on tuning, the two stages take alternate positions, and each carries the control
// that admitted it, its base failing by assertion and its known repair passing every check and one neighbor inside
// an attempt's budget.
func TestFreshRepairsAreFrozenByTheirRule(t *testing.T) {
	const rule = "wave 1, the 68 ranks in neither spent set in rank order, positions floor((2*i+1)*68/48), i=0..23, even i in stage one; a rank whose known repair does not reproduce and verify in the sandbox gives way to the next unseen rank above that the rule places nowhere; the neighbor is the first test by name beside the repair's own tests, then of its package, that passes on the known repair"
	var frozen struct {
		Panel, Rule string
		Budget      time.Duration
		Cases       []struct {
			Rank, Stage   int
			Case          presenceCase
			Undo, Streams []string
			Judge         time.Duration
		}
		Refused []struct {
			Rank int
			Why  string
		}
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_fresh.json", &frozen))
	if frozen.Panel != presencePanel || frozen.Rule != rule || frozen.Budget <= 0 {
		t.Fatalf("the fresh repairs are frozen under panel %s, budget %v and rule %q", frozen.Panel, frozen.Budget, frozen.Rule)
	}
	spent := map[int]bool{}
	for i, pin := range presencePins {
		spent[pin.Rank], spent[(2*i+1)*92/24] = true, true
	}
	var unseen []int
	for rank := range 92 {
		if !spent[rank] {
			unseen = append(unseen, rank)
		}
	}
	const count = 24
	if len(unseen) != 68 || len(frozen.Cases) != count {
		t.Fatalf("%d repairs are frozen of %d unseen, want %d of 68", len(frozen.Cases), len(unseen), count)
	}
	own, refused, taken, looked := map[int]bool{}, map[int]bool{}, map[int]bool{}, map[int]bool{}
	for i := range count {
		own[(2*i+1)*len(unseen)/(2*count)] = true
	}
	for _, refusal := range frozen.Refused {
		if refused[refusal.Rank] || spent[refusal.Rank] || strings.TrimSpace(refusal.Why) == "" {
			t.Fatalf("rank %d is refused twice, for nothing, or was spent", refusal.Rank)
		}
		refused[refusal.Rank] = true
	}
	bases, stages := map[string]bool{}, map[int]int{}
	for i, held := range frozen.Cases {
		at := (2*i + 1) * len(unseen) / (2 * count)
		for moved := 0; taken[at] || refused[unseen[at]] || moved > 0 && own[at]; moved++ {
			if moved == len(unseen) {
				t.Fatalf("the rule places no repair at position %d", i)
			}
			looked[unseen[at]] = true
			at = (at + 1) % len(unseen)
		}
		taken[at] = true
		c := held.Case
		if held.Rank != unseen[at] || held.Stage != 1+i%2 || bases[c.Base] || len(c.Base) != 40 {
			t.Fatalf("position %d holds rank %d in stage %d, and the rule places rank %d in stage %d", i, held.Rank, held.Stage, unseen[at], 1+i%2)
		}
		bases[c.Base] = true
		stages[held.Stage]++
		// A known repair owes one stream for every invocation of every check, and one for its neighbor.
		streams := 1
		var checked []*verifycmd.GoTestTarget
		for _, check := range c.Checks {
			parsed := testcheck.Must(verifycmd.ParseVerify(check))(t)
			streams += len(parsed.Segments)
			for _, seg := range parsed.Segments {
				checked = append(checked, seg.Target)
			}
		}
		neighbor := testcheck.Must(verifycmd.ParseVerify(c.Neighbor))(t)
		if len(c.Checks) == 0 || len(c.Paths) == 0 || len(neighbor.Segments) != 1 || neighbor.Segments[0].Target == nil || len(neighbor.Segments[0].Target.Names) != 1 {
			t.Fatalf("rank %d names no check, no file a patch may change, or no one neighbor: %q", held.Rank, c.Neighbor)
		}
		for _, target := range checked {
			if target.RunsTest(neighbor.Segments[0].Target.Names[0]) {
				t.Fatalf("rank %d protects a test its own checks run: %q", held.Rank, c.Neighbor)
			}
		}
		if len(held.Undo) != len(c.Checks) || len(held.Streams) != streams || held.Judge <= 0 || held.Judge >= frozen.Budget {
			t.Fatalf("rank %d holds %d undo assertions and %d streams of a known repair judged in %v, want %d and %d inside %v", held.Rank, len(held.Undo), len(held.Streams), held.Judge, len(c.Checks), streams, frozen.Budget)
		}
	}
	for _, refusal := range frozen.Refused {
		if !looked[refusal.Rank] {
			t.Fatalf("rank %d was refused where the rule never looked", refusal.Rank)
		}
	}
	if stages[1] != count/2 || stages[2] != count/2 {
		t.Fatalf("the stages hold %d and %d repairs, want %d each", stages[1], stages[2], count/2)
	}
}
