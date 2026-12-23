package main

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestOrdinarySearchPanel holds the kept table of the search to the frozen panel and to the search's rule, by its
// own reading of both. The search ran the qualified worker at the level and budget the panel was frozen at, on every
// scorable repair once and on no other: its attempts by exposure are the panel's scorable repairs by exposure. A
// repair an identical attempt had already scored stands as that attempt, and only a repair shown to no worker can have
// none. Every verified patch was read by the search's audit, a withdrawn one counts for no solve, and the counts add up
// across the exposures. A table with no run is no baseline.
func TestOrdinarySearchPanel(t *testing.T) {
	const ordered = "; the scorable repairs alone, those an identical attempt has already scored first, each standing as that attempt, then the rest, both in rank order"
	type count struct{ Attempts, Reused, Tested, Verified, Withdrawn int }
	var table struct {
		Rule string
		Run  *struct {
			Protocol                         presenceProtocol
			Series, Receipt                  artifact.ID
			Attempts, Reused, Tested, Solved int
			Verdict                          string
			Stages                           struct {
				Verified  int
				Withdrawn []int
			}
			Exposures map[string]count
			Audit     artifact.ID
			Audited   []struct {
				Base  string
				Held  int
				Broke []string
			}
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("repair_search.json"))(t), &table))
	panel := testcheck.Must(frozenPanel())(t)
	if table.Rule != panel.Rule+ordered || table.Run == nil {
		t.Fatalf("no search of the frozen panel is kept under its rule: %q", table.Rule)
	}
	run, p := table.Run, table.Run.Protocol
	if p.Panel != presencePanel || p.Rule != table.Rule || p.Search.DigestHex() != freshWorker || p.Information != panel.Shows || p.Wall != panel.Budget || !p.PositiveControls {
		t.Fatalf("the search ran worker %s at level %q for %v a task", p.Search, p.Information, p.Wall)
	}
	if series := testcheck.Must(artifact.JSONID(artifact.KindProfile, p))(t); series != run.Series || run.Receipt == (artifact.ID{}) {
		t.Fatalf("the search is not the series %s its protocol binds", series)
	}
	scorable, bases := map[string]int{}, map[string]string{}
	for _, r := range panel.Repairs {
		if r.Case != nil {
			scorable[r.Exposure]++
			bases[r.Case.Base] = r.Exposure
		}
	}
	var total count
	for exposure, held := range run.Exposures {
		if held.Attempts != scorable[exposure] || held.Reused > held.Attempts || held.Tested > held.Attempts || held.Verified > held.Tested || held.Withdrawn > held.Verified {
			t.Fatalf("the search counts %+v over the %d scorable %s repairs", held, scorable[exposure], exposure)
		}
		// A repair no worker had read has no earlier attempt to stand in.
		if held.Reused > 0 && (exposure == "unseen" || exposure == "fresh stage two") {
			t.Fatalf("the search reused %d attempts on %s repairs", held.Reused, exposure)
		}
		total.Attempts, total.Reused, total.Tested = total.Attempts+held.Attempts, total.Reused+held.Reused, total.Tested+held.Tested
		total.Verified, total.Withdrawn = total.Verified+held.Verified, total.Withdrawn+held.Withdrawn
	}
	if len(run.Exposures) != len(scorable) || total.Attempts != run.Attempts || total.Reused != run.Reused || total.Tested != run.Tested || total.Verified != run.Solved ||
		run.Solved != run.Stages.Verified || total.Withdrawn != len(run.Stages.Withdrawn) {
		t.Fatalf("the search's exposures add up to %+v, and it counts %d attempts, %d reused, %d tested and %d solved", total, run.Attempts, run.Reused, run.Tested, run.Solved)
	}
	if run.Solved > 0 && run.Audit == (artifact.ID{}) || len(run.Audited) != run.Solved {
		t.Fatalf("the search counts %d verified patches, and an audit read %d of them", run.Solved, len(run.Audited))
	}
	withdrawn := 0
	for _, solve := range run.Audited {
		if _, held := bases[solve.Base]; !held || solve.Held == 0 {
			t.Fatalf("the audit read a patch of %s, which is no scorable repair of the panel or one it held to nothing", solve.Base)
		}
		if len(solve.Broke) > 0 {
			withdrawn++
		}
	}
	if withdrawn != total.Withdrawn || (run.Solved == 0) != (run.Verdict == p.zeroVerdict()) {
		t.Fatalf("the search withdraws %d patches where its audit found %d broken, with verdict %q", total.Withdrawn, withdrawn, run.Verdict)
	}
	names := slices.Sorted(func(yield func(string) bool) {
		for exposure, held := range run.Exposures {
			if !yield(exposure + " " + strings.Repeat("+", held.Verified-held.Withdrawn) + strings.Repeat("-", held.Attempts-held.Verified+held.Withdrawn)) {
				return
			}
		}
	})
	t.Logf("credited (+) and not (-) by exposure:\n%s", strings.Join(names, "\n"))
}
