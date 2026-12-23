package main

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// The spent ladder asks one question of the 24 repairs already spent on tuning, at zero credit: whether the worker's
// zero is its own or the channel's. Each run widens only what the judge shows. The table keeps every run's protocol,
// receipt and counts, and names what the fresh qualification runs under.
const (
	ladderTable = "testdata/spent_ladder.json"
	// ladderRule was fixed before any wider level ran.
	ladderRule = "A scored run may show the names or the failing output, and the test source is read only to attribute a zero. Of the levels that tested at least 9 of 12 cases on each spent set, the scoreable one with the most verified repairs over both sets qualifies, the narrower on a tie. With a repair only where the tests are read, the zero is the channel's. With none at any level the worker is at its ceiling, and with no such level the harness limits it."
	// ladderBaseline is the worker as built before the ladder, on the second spent set.
	ladderBaseline = "d240a8bb603d5ae642f241c152425319fb217c599155831ee12b24b54c1b5597"
	// ladderWider is the search policy of the worker the two wider levels were measured on. A later worker is another
	// one: the table keeps what was measured, and a run it is to stand for names this policy.
	ladderWider  = "4e839e4ef4558ca2109e8451e6ca120b01433324045940f8964411a003d9b6a1"
	ladderTested = 9
)

var ladderLevels = []string{"", "output", "tests"}

// The spent sets are the only selections a ladder run may hold.
var ladderSets = map[string]string{
	"calibration": "evidence:sha256:c7fdd53eca90e48ca42a1699b578de5089d475ad916f5f324d78c8e0b35ad3ec",
	"original":    presenceSelection,
}

type ladderRun struct {
	Set                      string
	Protocol                 presenceProtocol
	Series, Receipt          artifact.ID
	Attempts, Tested, Solved int
	Verdict                  string
	Stages                   repairStages
}

type spentLadder struct {
	Rule      string
	Runs      []ladderRun
	Qualifies string
}

// ladderVerdict reads the rule off the runs, levels[i] being the information level of runs[i].
func ladderVerdict(runs []ladderRun, levels []string) string {
	verdict, most := "harness limited", -1
	for _, level := range ladderLevels {
		sets, solved := 0, 0
		for i, run := range runs {
			if levels[i] == level && run.Tested >= ladderTested {
				sets++
				solved += run.Solved
			}
		}
		if sets != len(ladderSets) {
			continue
		}
		if most < 0 {
			verdict, most = "worker ceiling", 0
		}
		switch {
		case solved <= most || level == "tests" && most > 0:
		case level == "tests":
			verdict = "tests only"
		case level == "":
			verdict, most = "names", solved
		default:
			verdict, most = level, solved
		}
	}
	return verdict
}

func TestSpentLadderReceipts(t *testing.T) {
	var table spentLadder
	testcheck.NoError(t, jsonfile.DecodeStrict(ladderTable, &table))
	var shown struct {
		Runs []struct{ Protocol struct{ Information string } }
	}
	testcheck.NoError(t, jsonfile.Decode(ladderTable, &shown))
	levels := make([]string, len(table.Runs))
	held := map[[2]string]bool{}
	for i, run := range table.Runs {
		level := shown.Runs[i].Protocol.Information
		levels[i] = level
		p := run.Protocol
		if series := testcheck.Must(artifact.JSONID(artifact.KindProfile, p))(t); series != run.Series || run.Receipt == (artifact.ID{}) {
			t.Fatalf("run %d is not the series %s its protocol binds", i, series)
		}
		if selection, spent := ladderSets[run.Set]; !spent || p.Selection != selection || p.Panel != presencePanel {
			t.Fatalf("run %d holds cases outside the two spent sets", i)
		}
		if !slices.Contains(ladderLevels, level) || held[[2]string{level, run.Set}] {
			t.Fatalf("run %d repeats or invents level %q on the %s set", i, level, run.Set)
		}
		held[[2]string{level, run.Set}] = true
		// Both wider levels are measured on one worker. The baseline is the worker as it was built before.
		if (level == "") == (p.Search.DigestHex() == ladderWider) || level == "" && run.Set == "calibration" && run.Series.DigestHex() != ladderBaseline {
			t.Fatalf("run %d at level %q was measured on another worker than search policy %s", i, level, ladderWider)
		}
		if run.Attempts != len(presencePins) || run.Tested > run.Attempts || run.Solved > run.Tested || run.Solved != run.Stages.Verified || (run.Solved == 0) != (run.Verdict == p.zeroVerdict()) {
			t.Fatalf("run %d counts %d solved of %d tested with verdict %q", i, run.Solved, run.Tested, run.Verdict)
		}
	}
	for _, level := range ladderLevels {
		for set := range ladderSets {
			if !held[[2]string{level, set}] {
				t.Fatalf("level %q has no run on the %s set", level, set)
			}
		}
	}
	if want := ladderVerdict(table.Runs, levels); table.Rule != ladderRule || table.Qualifies != want {
		t.Fatalf("the table qualifies %q where its runs say %q", table.Qualifies, want)
	}
}
