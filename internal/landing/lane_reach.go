package landing

import (
	"context"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"overgo/internal/plan"
)

// laneTestRuns runs the tests of the package directory pkg a card lane named, each in a go test of its own under the
// coverage of the whole module (plan.CoverArguments), and keeps the reach of each that passed (plan.PassReach), which
// the landing records under the commit it lands as (recordReaches), as the re-test runner keeps its own: every lane
// test leaves a record of what it executed, which one rule over records reads (one-rule-decides-what-runs/
// lane-tests-recorded). With no tests named the package runs whole, as before.
func (l *landing) laneTestRuns(ctx context.Context, arguments, environment []string, pkg string, tests []string) (string, error) {
	if len(tests) == 0 {
		return l.runIn(ctx, l.stageRoot(), environment, "go", append(slices.Clone(arguments), pkg)...)
	}
	module := ModulePath(l.stageRoot())
	var combined strings.Builder
	for _, test := range tests {
		run := append(slices.Clone(arguments), "-run", "^"+test+"$", pkg)
		profile := ""
		if module != "" {
			if made, err := os.CreateTemp(l.scratch, "cover-*.out"); err == nil {
				profile = made.Name()
				run = plan.CoverArguments(run, module, profile)
				_ = made.Close()
			}
		}
		out, err := l.runIn(ctx, l.stageRoot(), environment, "go", run...)
		combined.WriteString(out)
		if err != nil {
			_ = os.Remove(profile)
			return combined.String(), err
		}
		if key := plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test); profile != "" && slices.Contains(passedTests(out), key) {
			if reach, reachErr := plan.PassReach(l.stageRoot(), module, pkg, test, profile); reachErr == nil {
				l.keepReach(key, reach)
			} else {
				fmt.Fprintf(l.Log, "land: what %s executed is not kept: %v\n", key, reachErr)
			}
		}
		_ = os.Remove(profile)
	}
	return combined.String(), nil
}

// keepReach keeps what the pass of the test named key executed until the landing lands; lanes beside each other keep
// theirs at once.
func (l *landing) keepReach(key string, reach plan.ExecutedReach) {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	if l.reaches == nil {
		l.reaches = map[string]plan.ExecutedReach{}
	}
	l.reaches[key] = reach
}

// recordReaches records, at root, what each lane test the landing passed executed, under landed, the commit it landed
// as.
func (l *landing) recordReaches(root, landed string) error {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	for _, key := range slices.Sorted(maps.Keys(l.reaches)) {
		reach := l.reaches[key]
		reach.Commit = landed
		if err := plan.RecordTestReach(root, key, reach); err != nil {
			return err
		}
	}
	return nil
}
