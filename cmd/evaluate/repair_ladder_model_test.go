//go:build modeltest

package main

import (
	"errors"
	"flag"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

var updateLadder = flag.Bool("update-ladder", false, "rewrite the spent ladder's table from the receipts the data root holds")

// ladderBaselineSearch is the search policy of the worker as built before the ladder, which names its exports.
const ladderBaselineSearch = "b7bb2a0432eab41e137c1d74e010daa67eb8674079f4401e84c0794b4718c7c8"

// TestSpentLadderTableIsItsReceipts reads each run the ladder made from its export, checks the receipt against its
// own protocol, and holds the kept table to them. With -update-ladder it writes the table.
func TestSpentLadderTableIsItsReceipts(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	table := spentLadder{Rule: ladderRule}
	var levels []string
	for _, level := range ladderLevels {
		search := ladderWider
		if level == "" {
			search = ladderBaselineSearch
		}
		suffix := "-calibration-" + search[:12]
		if level != "" {
			suffix += "-" + level
		}
		for _, set := range []string{"calibration", "original"} {
			var held presenceExport
			err := jsonfile.DecodeStrict(presencePath(roots, suffix+strings.TrimPrefix("-"+set, "-calibration")), &held)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			testcheck.NoError(t, err)
			p := held.Reading
			if digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t); digest != held.Receipt || p.Protocol.Information != level || p.Protocol.Selection != ladderSets[set] {
				t.Fatalf("level %q on the %s set is not the receipt %s", level, set, digest)
			}
			testcheck.NoError(t, p.verify(p.Protocol))
			table.Runs = append(table.Runs, ladderRun{
				Set: set, Protocol: p.Protocol, Series: testcheck.Must(artifact.JSONID(artifact.KindProfile, p.Protocol))(t), Receipt: held.Receipt,
				Attempts: len(p.Attempts), Tested: held.CasesTested, Solved: p.Solved, Verdict: p.Verdict, Stages: held.Stages,
			})
			levels = append(levels, level)
			t.Logf("level %q, %s set: %d tested, %d solved of %d, %s", level, set, held.CasesTested, p.Solved, len(p.Attempts), held.Receipt)
		}
	}
	table.Qualifies = ladderVerdict(table.Runs, levels)
	if *updateLadder {
		testcheck.NoError(t, jsonfile.Write(ladderTable, table, 0644))
	}
	var kept spentLadder
	testcheck.NoError(t, jsonfile.DecodeStrict(ladderTable, &kept))
	if !reflect.DeepEqual(kept, table) {
		t.Fatalf("the kept table is not what the receipts hold, which qualify %q", table.Qualifies)
	}
}

// TestRepairJudgeReportsARealFailure runs the sandboxed judge on a module of one failing test, then on one that no
// longer builds: the wider level carries the assertion and the compiler's line, and the names carry neither.
func TestRepairJudgeReportsARealFailure(t *testing.T) {
	tree := t.TempDir()
	write := func(name, text string) {
		testcheck.NoError(t, os.WriteFile(filepath.Join(tree, name), []byte(text), 0600))
	}
	write("go.mod", "module overgo\n\ngo 1.24\n")
	// The sandbox hides the checkout's history under a mount of its own.
	testcheck.NoError(t, os.Mkdir(filepath.Join(tree, ".git"), 0700))
	testcheck.NoError(t, os.Mkdir(filepath.Join(tree, "size"), 0700))
	write("size/size.go", "package size\n\nconst size = 0\n")
	write("size/size_test.go", "package size\n\nimport \"testing\"\n\nfunc TestSize(t *testing.T) {\n\tif size != 1 {\n\t\tt.Fatalf(\"size %d, want 1\", size)\n\t}\n}\n")
	modules := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: "go", Args: []string{"env", "GOMODCACHE"}}))(t)
	const check = "go test -count=1 ./size -run ^TestSize$"
	for _, shows := range []string{"", showOutput} {
		judge := repairJudge{tree: tree, cache: t.TempDir(), modules: strings.TrimSpace(string(modules)), shows: shows, task: presenceCase{Checks: []string{check}}}
		write("size/size.go", "package size\n\nconst size = 0\n")
		var streams []string
		failed, said, err := judge.run(t.Context(), check, nil, &streams)
		testcheck.NoError(t, err)
		t.Logf("level %q on a failed assertion said %q", shows, said)
		if failed != "TestSize" || strings.Contains(said, "hidden test: size 0, want 1") != (shows != "") {
			t.Fatalf("level %q: failed %q, said %q", shows, failed, said)
		}
		write("size/size.go", "package size\n\nconst size = missing\n")
		failed, said, err = judge.run(t.Context(), check, nil, &streams)
		testcheck.NoError(t, err)
		t.Logf("level %q on a broken build said %q", shows, said)
		if !strings.HasPrefix(failed, "build ") || strings.Contains(said, "undefined: missing") != (shows != "") {
			t.Fatalf("level %q: failed %q, said %q", shows, failed, said)
		}
	}
}
