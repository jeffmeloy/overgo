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
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestRestorationInventoryAccountsForEveryFiledKey holds -replay-campaign to an inventory of every restoration target
// the plan has held since its pinned revision, once each by its key (linux-evidence/recover). Five loads read six
// times near 100 ms and then 130 ms, each a decline, and then 95 ms. The plan filed the first two declines at their
// targets, and the last two; then, before its pinned revision, it moved the second's to a reading of 101 ms by hand;
// after it, it filed the third under the key with its recipe in it, an alias, and dropped its row. The first two loads'
// attempts recorded no page-cache start, the third's recorded their files dropped, and so do the fourth's, whose cells,
// as cells published before they named a start, name none (SQA-818); the fifth's cells name none either and its attempts
// recorded dropped and partly resident files by turns. The inventory states each key's life in the plan, the readings
// that set each target, the target a move replaced included, what each target adds to its reading, the conditions and
// attempts it was read from, and what each attempt's own serving record states of its start; and it keeps open the
// targets whose start no record recovers, the fifth's among them, closing the third and the fourth.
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
		switch start {
		case runrecord.LoadStartDropped:
			observation.LoadCache = runrecord.LoadCache{FileBytes: uint64(attempts)}
		case runrecord.LoadStartResident:
			observation.LoadCache = runrecord.LoadCache{FileBytes: uint64(attempts), ResidentBytes: 1}
		}
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
	// Each load's cells name start, and the record of its index-th attempt states recorded(index).
	same := func(start runrecord.LoadStart) func(int) runrecord.LoadStart {
		return func(int) runrecord.LoadStart { return start }
	}
	loads := []struct {
		name     string
		start    runrecord.LoadStart
		recorded func(int) runrecord.LoadStart
	}{
		{"unrecorded", "", same("")}, {"moved", "", same("")}, {"dropped", runrecord.LoadStartDropped, same(runrecord.LoadStartDropped)},
		{"blank", "", same(runrecord.LoadStartDropped)},
		{"mixed", "", func(index int) runrecord.LoadStart {
			return []runrecord.LoadStart{runrecord.LoadStartDropped, runrecord.LoadStartResident}[index%2]
		}},
	}
	machine := runrecord.Machine{Host: "inventory", OS: "linux", Arch: "amd64"}
	published := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for index, value := range []float64{100, 101, 99, 100, 102, 100, 130, 95} {
		record := scorecard.Record{Commit: strings.Repeat("a", 40), Machine: machine}
		for _, load := range loads {
			row := scorecard.Row{Model: testutil.ArtifactID(t, artifact.KindModel, load.name), Name: load.name, Task: recipe.TaskForecast, Cells: map[metric.Name]scorecard.Cell{}}
			for _, column := range metric.Columns {
				row.Cells[column] = scorecard.Cell{Reason: "not read by this test"}
			}
			read := attempt(load.recorded(index))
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
	unrecorded, moved, dropped, blank, mixed := filed["unrecorded"], filed["moved"], filed["dropped"], filed["blank"], filed["mixed"]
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
	blanks := []string{row(blank.Key, blank.Target), row(mixed.Key, mixed.Target)}
	filedAt := commit("filed", append([]string{row(unrecorded.Key, unrecorded.Target), row(moved.Key, moved.Target)}, blanks...)...)
	pinned := commit("moved by hand", append([]string{row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101)}, blanks...)...)
	aliased := commit("filed under its alias", append([]string{row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101), row(alias, dropped.Target)}, blanks...)...)
	left := commit("landed", append([]string{row(unrecorded.Key, unrecorded.Target), row(moved.Key, 101)}, blanks...)...)

	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-root", repo, "-replay-campaign", records[7].Name, records[0].Name, pinned}, &output))
	inventory, found := strings.CutPrefix(output.String()[strings.Index(output.String(), "\nrestoration inventory: ")+1:], "restoration inventory: 5 targets, each once by its key")
	if !found {
		t.Fatalf("the replay printed %q; want an inventory of the 5 restoration targets", output.String())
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
		blank.Key: {fmt.Sprintf("plan: filed at %g in %s\n", blank.Target, short(filedAt)), fmt.Sprintf("target %g: %s", blank.Target, reference),
			"its load from its files dropped", recovered, "back at its target"},
		mixed.Key: {fmt.Sprintf("target %g: %s", mixed.Target, reference), "its load from a state its attempts did not record",
			"their own records state: 3 a load from files dropped, 3 a load from files partly resident; so their records do not recover its start",
			"open: its cell is not judged against the reference " + records[6].Name + " filed it against", "the reference's from a state its attempts did not record"},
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
	if listed, want := slices.Sorted(maps.Keys(entries)), slices.Sorted(slices.Values([]string{unrecorded.Key, moved.Key, alias, blank.Key, mixed.Key})); !slices.Equal(listed, want) {
		t.Errorf("the inventory lists %v; want exactly the keys filed, %v", listed, want)
	}
}

// TestRecoveredLoadStartIsSharedByGapAndCampaign holds -scorecard -gap, the campaign's close as -replay-campaign replays
// it, and the replay's inventory to one reading of the page-cache start a decline's target was set from (SQA-818): the
// one every attempt that reading names states in its own serving record, whole. The fixture's forecast load reads six
// times near 100 ms and then 130 ms in records published before the store's own, whose load from files the case names
// reads 95 ms, each earlier reading from an attempt of its own. Where the earlier readings name no start, as readings
// published before cells named one, and their attempts all state dropped files, or all partly resident ones, the target
// stands under that start and the faster load closes it, in all three alike. Where the attempts state both by turns, one
// lost part of its record, they state none, or they state another start than the readings name, the start is unknown
// and the decline stays open in all three: no value or date stands in for a start.
func TestRecoveredLoadStartIsSharedByGapAndCampaign(t *testing.T) {
	t.Parallel()
	dropped, resident := runrecord.LoadStartDropped, runrecord.LoadStartResident
	same := func(start runrecord.LoadStart) func(int) runrecord.LoadStart {
		return func(int) runrecord.LoadStart { return start }
	}
	for _, test := range []struct {
		name            string
		named, now      runrecord.LoadStart
		recorded        func(int) runrecord.LoadStart
		lost            int
		closed          bool
		inventory, open string
	}{
		{name: "unnamed starts whose attempts all state dropped files", now: dropped, recorded: same(dropped), lost: -1, closed: true,
			inventory: "their own records state: 6 a load from files dropped; so their records recover its start: dropped"},
		{name: "unnamed starts whose attempts all state partly resident files", now: resident, recorded: same(resident), lost: -1, closed: true,
			inventory: "their own records state: 6 a load from files partly resident; so their records recover its start: partly resident"},
		{name: "unnamed starts whose attempts state both by turns", now: dropped, lost: -1,
			recorded:  func(index int) runrecord.LoadStart { return []runrecord.LoadStart{dropped, resident}[index%2] },
			inventory: "so their records do not recover its start: they state no one start", open: "the reference's from a state its attempts did not record"},
		{name: "unnamed starts one of whose attempts lost part of its record", now: dropped, recorded: same(dropped), lost: 2,
			inventory: "so their records do not recover its start: attempts it names lost part of their record", open: "the reference's from a state its attempts did not record"},
		{name: "unnamed starts whose attempts state none", now: dropped, recorded: same(""), lost: -1,
			inventory: "their own records state: 6 no load start; so their records do not recover its start", open: "the reference's from a state its attempts did not record"},
		{name: "readings that name dropped files their attempts state partly resident", named: dropped, now: dropped, recorded: same(resident), lost: -1,
			inventory: "so their records do not recover its start: they state a load from files partly resident, its reading a load from files dropped",
			open:      "the reference's from a state its attempts did not record"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			roots, repo := measuredFixture(t)
			head := runTestGit(t, repo, "rev-parse", "HEAD")
			store := testcheck.Must(overgodb.Open(roots.Store))(t)
			environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
			forecastModel := testutil.ArtifactID(t, artifact.KindModel, "scorecard-forecast")
			forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, forecastModel))(t)
			earlier := testutil.ArtifactID(t, artifact.KindRecipe, "earlier readings recipe")
			testutil.PublishArtifact(t, store, earlier)
			attempts := 0
			// attempt is a serving attempt of the forecast model under recipeID that timed its load at took, from start,
			// losing a sample where lost says so.
			attempt := func(recipeID artifact.ID, took time.Duration, start runrecord.LoadStart, lost bool) artifact.ID {
				attempts++
				observation := runrecord.ServingObservation{Version: artifact.InitialDocumentVersion, Model: forecastModel, Recipe: recipeID, Environment: environment.ID,
					Task: recipe.TaskForecast, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Unix(int64(100+attempts), 0).UnixNano(), MeasuredNS: uint64(time.Second),
					CodeCommit: head, Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(took)}}}
				switch start {
				case dropped:
					observation.LoadCache = runrecord.LoadCache{FileBytes: uint64(attempts)}
				case resident:
					observation.LoadCache = runrecord.LoadCache{FileBytes: uint64(attempts), ResidentBytes: 1}
				}
				if lost {
					observation.Lost = []string{"the finish hardware sample, which the device did not give: refused"}
				}
				return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
			}
			var read []artifact.ID
			for index := range 7 {
				read = append(read, attempt(earlier, 100*time.Millisecond, test.recorded(index), index == test.lost))
			}
			for range 3 {
				attempt(forecast.ID, 95*time.Millisecond, test.now, false)
			}
			testcheck.NoError(t, store.Close())
			var output bytes.Buffer
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
			own := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()[0]
			at := slices.IndexFunc(own.Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
			if at < 0 || own.Rows[at].Cells[metric.Load].Value != 95 || own.Rows[at].Cells[metric.Load].Start != test.now {
				t.Fatalf("the store's own scorecard reads its forecast load as %+v; want 95 ms from files %s", own.Rows, test.now)
			}
			measured := own.Rows[at].Cells[metric.Load]
			published, _ := own.Published()
			for index, value := range []float64{100, 101, 99, 100, 102, 100, 130} {
				earlierRecord := own
				earlierRecord.Rows = slices.Clone(own.Rows)
				earlierRecord.Rows[at].Cells = maps.Clone(own.Rows[at].Cells)
				earlierRecord.Rows[at].Cells[metric.Load] = scorecard.Cell{Value: value, Unit: "ms", Environment: measured.Environment, Policy: measured.Policy, Start: test.named,
					Source: read[index], Repeats: []float64{value}, RepeatSources: []artifact.ID{read[index]}, RunRepeats: 1, Contract: measured.Contract}
				testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), published.Add(time.Duration(index-7)*time.Hour), earlierRecord))(t)
			}
			records := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Records()
			filing, _ := testcheck.Must(scorecard.OpenHistory(ctx, roots.Store))(t).Through(records[6].Name)
			gaps := slices.DeleteFunc(records[6].Gaps(scorecard.Reference(filing)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
			if len(gaps) != 1 {
				t.Fatalf("130 ms after six readings near 100 ms filed %+v; want one decline", gaps)
			}
			key, target := gaps[0].Key, strconv.FormatFloat(gaps[0].Target, 'g', -1, 64)
			testcheck.WriteTextFile(t, repo, "docs/plan.json", `{"items": [{"id": "`+key+`", "steps": [{"id": "do", "verify": "go run ./cmd/validate -scorecard -gap `+key+` -target `+target+`"}]}]}`+"\n")
			runTestGit(t, repo, "add", "-A")
			runTestGit(t, repo, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "-q", "-m", "filed")
			pinned := runTestGit(t, repo, "rev-parse", "HEAD")

			output.Reset()
			gapErr := runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo, "-gap", key, "-target", target}, &output)
			gapClosed := gapErr == nil && strings.Contains(output.String(), key+" is closed")
			output.Reset()
			testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-root", repo, "-replay-campaign", own.Name, records[0].Name, pinned}, &output))
			findings, inventory, _ := strings.Cut(output.String(), "\nrestoration inventory: ")
			campaignClosed := !strings.Contains(findings, key+" is open")
			inventoryClosed := strings.Contains(inventory, "back at its target")
			if gapClosed != test.closed || campaignClosed != test.closed || inventoryClosed != test.closed {
				t.Errorf("-gap closed %t (%v), the campaign %t and its inventory %t; want all %t\n%s", gapClosed, gapErr, campaignClosed, inventoryClosed, test.closed, output.String())
			}
			if !strings.Contains(inventory, test.inventory) {
				t.Errorf("the inventory says %q; want it to say %q", inventory, test.inventory)
			}
			if test.open != "" && (gapErr == nil || !strings.Contains(gapErr.Error(), test.open) || !strings.Contains(findings, test.open)) {
				t.Errorf("-gap says %v and the campaign %q; want both to say %q", gapErr, findings, test.open)
			}
		})
	}
}
