package main

import (
	"bytes"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestRestorationInventoryAccountsForEveryFiledKey holds -replay-campaign to an inventory of every restoration target
// the plan has held since its pinned revision, once each by its key (linux-evidence/recover). Three loads read six
// times near 100 ms and then 130 ms, each a decline, and then 95 ms. The plan filed the first two declines at their
// targets; then, before its pinned revision, it moved the second's to a reading of 101 ms by hand; after it, it filed
// the third under the key with its recipe in it, an alias, and dropped its row. The first two loads' attempts recorded no
// page-cache start, the third's recorded their files dropped. The inventory states each key's life in the plan, the
// readings that set each target, the target a move replaced included, what each target adds to its reading, the
// conditions and attempts it was read from, and what each attempt's own serving record states of its start; and it
// keeps open the targets whose start no record recovers, closing the third.
func TestRestorationInventoryAccountsForEveryFiledKey(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots := scorecardFixture(t)
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	served := testutil.ArtifactID(t, artifact.KindModel, "inventory model")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "inventory recipe")
	testutil.PublishArtifact(t, store, served)
	testutil.PublishArtifact(t, store, scope)
	attempts := 0
	// attempt is a new serving attempt of the model in the store, its load started from start.
	attempt := func(start runrecord.LoadStart) artifact.ID {
		attempts++
		observation := runrecord.ServingObservation{Version: artifact.InitialDocumentVersion, Model: served, Recipe: scope, Environment: environment.ID, Task: recipe.TaskForecast,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Unix(int64(attempts), 0).UnixNano(), MeasuredNS: uint64(time.Second)}
		if start == runrecord.LoadStartDropped {
			observation.LoadCache = runrecord.LoadCache{FileBytes: uint64(attempts)}
		}
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
	loads := []struct {
		name  string
		start runrecord.LoadStart
	}{{"unrecorded", ""}, {"moved", ""}, {"dropped", runrecord.LoadStartDropped}}
	machine := runrecord.Machine{Host: "inventory", OS: "linux", Arch: "amd64"}
	published := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for index, value := range []float64{100, 101, 99, 100, 102, 100, 130, 95} {
		record := scorecard.Record{Commit: strings.Repeat("a", 40), Machine: machine}
		for _, load := range loads {
			row := scorecard.Row{Model: testutil.ArtifactID(t, artifact.KindModel, load.name), Name: load.name, Task: recipe.TaskForecast, Cells: map[metric.Name]scorecard.Cell{}}
			for _, column := range metric.Columns {
				row.Cells[column] = scorecard.Cell{Reason: "not read by this test"}
			}
			read := attempt(load.start)
			row.Cells[metric.Load] = scorecard.Cell{Value: value, Unit: "ms", Environment: environment.ID, Start: load.start, Source: read, Repeats: []float64{value},
				RepeatSources: []artifact.ID{read}, RunRepeats: 1, Contract: scorecard.Contract{Metric: "load phase", Origin: "serving", Scope: scope}}
			record.Rows = append(record.Rows, row)
		}
		testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), published.Add(time.Duration(index)*time.Hour), record))(t)
	}
	testcheck.NoError(t, store.Close())
	history := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t)
	records := history.Records()
	filing, _ := history.Through(records[6].Name)
	filed := map[string]scorecard.Gap{}
	for _, gap := range records[6].Gaps(scorecard.Reference(filing)) {
		if gap.Kind == metric.Regressed {
			filed[strings.Fields(gap.Title)[1]] = gap
		}
	}
	if len(filed) != len(loads) {
		t.Fatalf("130 ms after six readings near 100 ms filed %+v; want a decline of each load", filed)
	}
	unrecorded, moved, dropped := filed["unrecorded"], filed["moved"], filed["dropped"]
	alias := dropped.Aliases[0]

	repo, _ := fixtureRepository(t)
	row := func(key string, target float64) string {
		return `{"id": "` + key + `", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap ` + key + ` -target ` + strconv.FormatFloat(target, 'g', -1, 64) + `"}]}`
	}
	commit := func(message string, rows ...string) string {
		testcheck.WriteTextFile(t, repo, "docs/plan.json", `{"items": [`+strings.Join(rows, ", ")+`]}`+"\n")
		runTestGit(t, repo, "add", "-A")
		runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", message)
		return runTestGit(t, repo, "rev-parse", "HEAD")
	}
	filedAt := commit("filed", row(unrecorded.Key, unrecorded.Target), row(moved.Key, moved.Target))
	pinned := commit("moved by hand", row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101))
	aliased := commit("filed under its alias", row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101), row(alias, dropped.Target))
	left := commit("landed", row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101))

	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-root", repo, "-replay-campaign", records[7].Name, records[0].Name, pinned}, &output))
	inventory, found := strings.CutPrefix(output.String()[strings.Index(output.String(), "\nrestoration inventory: ")+1:], "restoration inventory: 3 targets, each once by its key")
	if !found {
		t.Fatalf("the replay printed %q; want an inventory of the 3 restoration targets", output.String())
	}
	entries := map[string]string{}
	for _, entry := range strings.Split(inventory, "\n- ")[1:] {
		key, _, _ := strings.Cut(entry, " ")
		if _, twice := entries[key]; twice {
			t.Errorf("the inventory lists %s twice", key)
		}
		entries[key] = entry
	}
	short := func(revision string) string { return revision[:12] }
	reference := "set by the reference " + records[6].Name + " filed it against: "
	notRecovered, recovered := "their own records state: 6 no load start; so their records do not recover its start", "their own records state: 6 a load from files dropped; so their records recover its start: dropped"
	for key, want := range map[string][]string{
		unrecorded.Key: {fmt.Sprintf("plan: filed at %g in %s\n", unrecorded.Target, short(filedAt)), fmt.Sprintf("target %g: %s", unrecorded.Target, reference), "6 attempts: ", notRecovered,
			"its load from a state its attempts did not record", "open: the reference " + records[6].Name + " filed it against, which set its target"},
		moved.Key: {fmt.Sprintf("plan: filed at %g in %s; moved to 101 in %s\n", moved.Target, short(filedAt), short(pinned)),
			"target 101: set by the reading of " + records[1].Name + " it was set to: 101 ms, allowed 0, under ", "1 attempts: ",
			fmt.Sprintf("target %g: %s", moved.Target, reference), "open: the reading of " + records[1].Name + " it was set to, which set its target 101, timed its load from a state"},
		alias: {fmt.Sprintf("plan: filed at %g in %s; left out in %s\n", dropped.Target, short(aliased), short(left)), fmt.Sprintf("target %g: %s", dropped.Target, reference),
			"its load from its files dropped", recovered, "back at its target"},
	} {
		entry, listed := entries[key]
		if !listed {
			t.Errorf("the inventory lists no %s: %q", key, inventory)
			continue
		}
		for _, line := range want {
			if !strings.Contains(entry, line) {
				t.Errorf("the inventory's %s says %q; want it to say %q", key, entry, line)
			}
		}
	}
	if listed, want := slices.Sorted(maps.Keys(entries)), slices.Sorted(slices.Values([]string{unrecorded.Key, moved.Key, alias})); !slices.Equal(listed, want) {
		t.Errorf("the inventory lists %v; want exactly the keys filed, %v", listed, want)
	}
}
