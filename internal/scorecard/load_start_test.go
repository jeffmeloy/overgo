package scorecard

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestALoadReadingIsJudgedAgainstReadingsTimedItsWay holds a load's reading to the population of loads that started
// from the page-cache state its own did (load-from-dropped-files): 12 of 17 regressed rows of 2026-12-12 traced to
// what an earlier cell had left cached, which no record named, and a primed load reads half an evicted one's time. Its
// state is read from its attempts' own record (runrecord.LoadCache), and a reading whose attempts record none, every
// reading stored before attempts recorded one, is of a state nobody knows and joins no recorded one.
//
// Six readings of a legacy load near 100 ms and five of loads from dropped files near 200 ms stand side by side: the
// reference of the newest recorded reading reads the five alone, so a reading of 203 ms holds, where the eleven had
// set the reference at 100 ms and filed it as a decline. A first reading from dropped files after six legacy ones is
// Unknown, not a decline: no reading of its population judges it. Records holding both still publish and read back,
// each reading with its own state. And the attempts a reading is the median of, which judge a cell its records are too
// few for (Cell.Repeats), are those whose loads started as its own did: an attempt from dropped files after five legacy
// ones holds one attempt of its own, which judges nothing, so a run measures it again (OwnAttempts).
func TestALoadReadingIsJudgedAgainstReadingsTimedItsWay(t *testing.T) {
	t.Parallel()
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "load start environment")
	contract := Contract{Metric: "load phase", Origin: originServing, Scope: testutil.ArtifactID(t, artifact.KindRecipe, "load start recipe")}
	row := Row{Model: testutil.ArtifactID(t, artifact.KindModel, "load start model"), Name: "load start", Task: recipe.TaskImageGen}
	sources := 0
	// record is a record whose row's load reads value, from dropped files where dropped says so, and states why each
	// other column holds no reading, as a published record must.
	record := func(value float64, dropped bool) Record {
		sources++
		cell := Cell{Value: value, Unit: "ms", Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("load start attempt %d", sources)),
			Environment: environment, Contract: contract}
		if dropped {
			testcheck.NoError(t, json.Unmarshal([]byte(`{"start":"dropped"}`), &cell))
		}
		held := row
		held.Cells = map[metric.Name]Cell{metric.Load: cell}
		for _, column := range metric.Columns {
			if column != metric.Load {
				held.Cells[column] = gap("not read by this test")
			}
		}
		return Record{Rows: []Row{held}}
	}
	legacy := []float64{100, 101, 99, 100, 102, 100}
	var records []Record
	for _, value := range legacy {
		records = append(records, record(value, false))
	}
	declines := func(history History) []Gap {
		newest := history.records[len(history.records)-1]
		return slices.DeleteFunc(newest.Gaps(Reference(history)), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	}

	first := History{records: append(slices.Clone(records), record(203, true))}
	reference := Reference(first)
	pair := first.records[len(first.records)-1].Pairs(*reference)[0]
	if compared := pair.Compare(metric.Load); len(compared) != 1 || compared[0].Verdict != Unknown {
		t.Errorf("the first load from dropped files after legacy ones compares %+v; want Unknown, no reading of its population judging it", compared)
	}
	if filed := declines(first); len(filed) != 0 {
		t.Errorf("the first load from dropped files after legacy ones files %+v; want no decline across populations", filed)
	}

	for _, value := range []float64{200, 202, 198, 201, 199} {
		records = append(records, record(value, true))
	}
	side := History{records: append(slices.Clone(records), record(203, true))}
	if judged := Reference(side).Rows[0].Cells[metric.Load]; judged.Value < 198 || judged.unjudged != "" {
		t.Errorf("the reference of a load from dropped files holds %v (%s); want the level of the five readings from dropped files, 199, the legacy ones at 100 read by none", judged.Value, judged.unjudged)
	}
	if filed := declines(side); len(filed) != 0 {
		t.Errorf("a load of 203 ms from dropped files beside five from dropped files near 200 ms files %+v; want none", filed)
	}

	directory := t.TempDir()
	published := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for index, one := range []Record{records[0], records[len(records)-1]} {
		testcheck.Must(Publish(directory, published.Add(time.Duration(index)*time.Second), one))(t)
	}
	read := testcheck.Must(readRecords(directory))(t)
	var stated []bool
	for _, one := range read {
		stated = append(stated, bytes.Contains(testcheck.Must(json.Marshal(one.Rows[0].Cells[metric.Load]))(t), []byte(`"start":"dropped"`)))
	}
	if !slices.Equal(stated, []bool{false, true}) {
		t.Errorf("records of a legacy load and one from dropped files read back stating a start %v; want the second alone", stated)
	}

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	machine := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	served := testutil.ArtifactID(t, artifact.KindRecipe, "load start served")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "load-start/authorities", Artifacts: []artifact.Descriptor{{ID: row.Model}, {ID: served}}}))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(machine.Batch("load-start/environment"))(t)))(t)
	commit := strings.Repeat("a", 40)
	for index := range len(legacy) {
		observation := runrecord.ServingObservation{
			Model: row.Model, Recipe: served, Environment: machine.ID, Task: recipe.TaskImageGen, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: int64(index + 1), MeasuredNS: uint64(time.Second), CodeCommit: commit,
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}},
		}
		if index == len(legacy)-1 {
			testcheck.NoError(t, json.Unmarshal([]byte(`{"load_cache":{"file_bytes":4096,"resident_bytes":0}}`), &observation))
		}
		testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t)
	}
	testcheck.NoError(t, store.Refresh(ctx))
	if own := testcheck.Must(OwnAttempts(ctx, store))(t)(served, false); own.Readings != 1 || own.Held != 1 {
		t.Errorf("a load from dropped files after five legacy ones holds %+v, want one reading", own)
	}
	summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{machine.ID: true}))(t)
	load := loadCell(evaluation.BenchmarkSummary{}, false, summaries[served])
	if !bytes.Contains(testcheck.Must(json.Marshal(load))(t), []byte(`"start":"dropped"`)) || len(load.Repeats) != 1 {
		t.Errorf("the load cell of a load from dropped files after five legacy ones is %+v; want it read from dropped files, of its one attempt", load)
	}
}

// TestRestorationRequiresTheOriginalMeasurementConditions holds a decline's restoration, in a campaign's close
// (History.CheckCampaign), to the reading that set its target and the conditions it was read under (SQA-813). The
// history is SenseNova-U1-8B-MoT-Infographic-V3's whole output at the size a person asks for: six readings near 125 s
// whose loads recorded no page-cache start, as every reading before load-from-dropped-files did, then 132867 ms, a
// decline filed with a target of 129580.115941 ms (scorecard-regressed-32302de5df125913); then seven readings timed from
// dropped files, 132 to 137 s, the newest the campaign's baseline; then dbec630a2's 110278 ms from dropped files. The
// baseline and the rolling reference hold that reading, and the target's value does too, but the target was read from
// loads of a state nobody recorded, so the decline stays open, saying so, and the same holds for a reading at a smaller
// request or under another environment, and for one of a model that took the declined model's place. Read from a start
// as unrecorded as the target's, by the declined model or the one in its place, the same 110278 ms stays open too: two
// loads whose starts nobody recorded may have started from any (TestMissingLoadStatesCannotProveRestoration). A target
// no decline in the history filed, and one two readings under different conditions were set to, stay open too.
func TestRestorationRequiresTheOriginalMeasurementConditions(t *testing.T) {
	t.Parallel()
	declined, heir := testutil.ArtifactID(t, artifact.KindModel, "sensenova"), testutil.ArtifactID(t, artifact.KindModel, "sensenova-heir")
	here, elsewhere := testutil.ArtifactID(t, artifact.KindEvidence, "sensenova-environment"), testutil.ArtifactID(t, artifact.KindEvidence, "another-environment")
	requested := media.Preset{Width: 2048, Height: 2048, Steps: 50, Guidance: 4.5, Sampler: "flow Euler", Shift: 3}
	smaller := requested
	smaller.Width, smaller.Height = 1024, 1024
	type conditions struct {
		start       runrecord.LoadStart
		preset      media.Preset
		environment artifact.ID
		model       artifact.ID
		succeeds    []artifact.ID
	}
	filed := conditions{preset: requested, environment: here, model: declined}
	// record is a record whose row holds the whole output at the size a person asks for, read under read; every other
	// cell is unmeasured.
	record := func(name string, value float64, read conditions) Record {
		row := Row{Model: read.model, Name: "SenseNova-U1-8B-MoT-Infographic-V3", Task: recipe.TaskImageGen, Succeeds: read.succeeds, Cells: map[metric.Name]Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = gap("not read by this test")
		}
		row.Warm = []Cell{{Value: value, Unit: "ms", Environment: read.environment, Start: read.start, Preset: read.preset,
			Contract: Contract{Metric: userSizeTimeMetric, Origin: originServing, Scope: testutil.ArtifactID(t, artifact.KindRecipe, "sensenova-recipe")}}}
		return Record{Name: name, Rows: []Row{row}}
	}
	var before []Record
	for index, value := range []float64{126441.636663, 125692.611086, 125614.109416, 125010.998654, 125150.974109, 125704.616838} {
		before = append(before, record(fmt.Sprintf("unrecorded %d", index), value, filed))
	}
	before = append(before, record("filed", 132867.177403, filed))
	gaps := slices.DeleteFunc(before[len(before)-1].Gaps(Reference(History{records: before})), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	if len(gaps) != 1 || fmt.Sprintf("%.12g", gaps[0].Target) != "129580.115941" {
		t.Fatalf("132867 ms after six readings near 125 s filed %+v, want one decline to restore to 129580.115941 ms", gaps)
	}
	key := gaps[0].Key
	// history is the records that filed the decline, then seven readings and the newest under after, the newest at now.
	history := func(after conditions, now float64) []Record {
		records := slices.Clone(before)
		for index, value := range []float64{132490.535730, 133256.064835, 135166.965504, 134400.035448, 136758.317267, 134305.190482, 136478.360059} {
			records = append(records, record(fmt.Sprintf("after %d", index), value, after))
		}
		records[len(records)-1].Name = "baseline"
		return append(records, record("newest", now, after))
	}
	dropped := filed
	dropped.start = runrecord.LoadStartDropped
	atSmaller := filed
	atSmaller.preset = smaller
	moved := filed
	moved.environment = elsewhere
	inherited := dropped
	inherited.model, inherited.succeeds = heir, []artifact.ID{declined}
	inheritedHere := filed
	inheritedHere.model, inheritedHere.succeeds = heir, []artifact.ID{declined}
	for _, test := range []struct {
		name    string
		records []Record
		target  float64
		open    string
	}{
		{"dbec630a2's 110278 ms from dropped files", history(dropped, 110278.424547), gaps[0].Target,
			"is open: its cell is not judged against the reference filed filed it against, which set its target 129580.115941: its load started from its files dropped, the reference's from a state its attempts did not record"},
		{"a reading at a smaller request", history(atSmaller, 110278.424547), gaps[0].Target, "measured at 1024 x 1024"},
		{"a reading under another environment", history(moved, 110278.424547), gaps[0].Target, "measured under environment"},
		{"a reading of the model in its place from dropped files", history(inherited, 110278.424547), gaps[0].Target, "its load started from its files dropped"},
		{"a target no decline filed", history(filed, 110278.424547), gaps[0].Target + 1, "no decline the history filed and no reading it holds sets its target"},
		{"a target two readings under different conditions were set to", append(history(dropped, 110278.424547), record("set by hand", 125150.974109, dropped)), 125150.974109,
			"is not judged against the reading of unrecorded 4 it was set to"},
		{"the same reading from a start as unrecorded", history(filed, 110278.424547), gaps[0].Target, "timed its load from a state its attempts did not record, and so does its cell"},
		{"the same reading of the model in its place from one", history(inheritedHere, 110278.424547), gaps[0].Target, "timed its load from a state its attempts did not record, and so does its cell"},
	} {
		records := test.records
		if test.name == "a target two readings under different conditions were set to" {
			// The reading set by hand is published before the newest, which it does not replace.
			last := len(records) - 1
			records[last-1], records[last] = records[last], records[last-1]
		}
		_, err := (History{records: records}).CheckCampaign("baseline", map[string]Target{key: {Value: test.target}})
		switch {
		case test.open == "" && err != nil:
			t.Errorf("%s: the campaign does not close: %v", test.name, err)
		case test.open != "" && (err == nil || !strings.Contains(err.Error(), key+" is open") || !strings.Contains(err.Error(), test.open)):
			t.Errorf("%s: the campaign closes or refuses with %v; want %s open saying %q", test.name, err, key, test.open)
		}
	}
}

// TestMissingLoadStatesCannotProveRestoration holds a load's restoration to a start known to match the start of the
// reading that set its target (linux-evidence/recover). Every one of the 17 targets the plan pinned at 11e4f6a25^ was
// set from loads whose attempts recorded no page-cache start, and a reading whose attempts recorded none either matched
// them by an equal start, none; so, by an equal value, did the reading a plan set a target to by hand. A load's
// restoration closes only where the reading that set its target and the cell judged against it both recorded the start
// they share, whatever their values or dates say:
//   - a decline filed against loads of unrecorded starts stays open under a faster load of an unrecorded start, and a
//     target set by hand to such a reading stays open under a load of the same value
//   - a timing that excludes its load records no start and misses none: a faster prefill closes its decline
//   - a decline filed against loads from dropped files closes under a faster load from dropped files, and so it does
//     where a later record finds the decline again at its target, which files nothing
//   - two different readings of a target's value set it ambiguously, and two keys of one cell, its own and its recipe's,
//     hold one decline to two targets: each stays open
func TestMissingLoadStatesCannotProveRestoration(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "missing start model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "missing start environment")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "missing start recipe")
	attempts := 0
	// record is a record whose row reads value on measure in column, its load started from start, from an attempt of
	// its own; every other column is unmeasured.
	record := func(column metric.Name, measure string, value float64, start runrecord.LoadStart) Record {
		attempts++
		row := Row{Model: model, Name: "missing start", Task: recipe.TaskImageGen, Cells: map[metric.Name]Cell{}}
		for _, other := range metric.Columns {
			row.Cells[other] = gap("not read by this test")
		}
		row.Cells[column] = Cell{Value: value, Unit: "ms", Environment: environment, Start: start, Contract: Contract{Metric: measure, Origin: originServing, Scope: scope},
			Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("missing start attempt %d", attempts))}
		return Record{Name: fmt.Sprintf("record %d", attempts), Rows: []Row{row}}
	}
	// filed is six readings near 100 ms and the seventh, 130 ms, and the decline it files.
	filed := func(column metric.Name, measure string, start runrecord.LoadStart) ([]Record, Gap) {
		var records []Record
		for _, value := range []float64{100, 101, 99, 100, 102, 100, 130} {
			records = append(records, record(column, measure, value, start))
		}
		gaps := slices.DeleteFunc(records[len(records)-1].Gaps(Reference(History{records: records})), func(gap Gap) bool { return gap.Kind != metric.Regressed })
		if len(gaps) != 1 || len(gaps[0].Aliases) == 0 {
			t.Fatalf("130 ms after six readings near 100 ms of %s from %q files %+v; want one decline with its aliases", measure, start, gaps)
		}
		return records, gaps[0]
	}
	unrecorded, unrecordedGap := filed(metric.Load, "load phase", "")
	prefills, prefillGap := filed(metric.FirstOutput, "time to prefill", "")
	dropped, droppedGap := filed(metric.Load, "load phase", runrecord.LoadStartDropped)
	const unmatched = "timed its load from a state its attempts did not record, and so does its cell"
	for _, test := range []struct {
		name    string
		history []Record
		now     Record
		targets map[string]Target
		open    []string
	}{
		{"a faster load of an unrecorded start, the decline filed against loads of unrecorded starts", unrecorded, record(metric.Load, "load phase", 95, ""),
			map[string]Target{unrecordedGap.Key: {Value: unrecordedGap.Target}}, []string{unrecordedGap.Key + " is open: the reference record 7 filed it against", unmatched}},
		{"a load of the value of the reading a plan set its target to, neither start recorded", unrecorded[:6], record(metric.Load, "load phase", 101, ""),
			map[string]Target{unrecordedGap.Key: {Value: 101}}, []string{unrecordedGap.Key + " is open: the reading of record 2 it was set to", unmatched}},
		{"a faster prefill, the decline filed against prefills", prefills, record(metric.FirstOutput, "time to prefill", 95, ""),
			map[string]Target{prefillGap.Key: {Value: prefillGap.Target}}, nil},
		{"a faster load from dropped files, the decline filed against loads from dropped files", dropped, record(metric.Load, "load phase", 95, runrecord.LoadStartDropped),
			map[string]Target{droppedGap.Key: {Value: droppedGap.Target}}, nil},
		{"the same, the decline found again at its target by a later record", append(slices.Clone(dropped), record(metric.Load, "load phase", 128, runrecord.LoadStartDropped)),
			record(metric.Load, "load phase", 95, runrecord.LoadStartDropped), map[string]Target{droppedGap.Key: {Value: droppedGap.Target}}, nil},
		{"a load of the value two different readings from dropped files read", append(slices.Clone(dropped[:6]), record(metric.Load, "load phase", 101, runrecord.LoadStartDropped)),
			record(metric.Load, "load phase", 101, runrecord.LoadStartDropped), map[string]Target{droppedGap.Key: {Value: 101}},
			[]string{droppedGap.Key + " is open: 2 different readings set its target 101"}},
		{"a faster load from dropped files, the decline filed under its own key and its recipe's", dropped, record(metric.Load, "load phase", 95, runrecord.LoadStartDropped),
			map[string]Target{droppedGap.Key: {Value: droppedGap.Target}, droppedGap.Aliases[0]: {Value: droppedGap.Target}},
			[]string{droppedGap.Key + " is open: ", droppedGap.Aliases[0] + " is open: ", "name its one cell, so one decline holds two targets"}},
	} {
		err := History{records: test.history}.Restored(test.now.Rows, test.targets)
		switch {
		case len(test.open) == 0 && err != nil:
			t.Errorf("%s: not restored: %v", test.name, err)
		case len(test.open) > 0 && (err == nil || slices.ContainsFunc(test.open, func(want string) bool { return !strings.Contains(err.Error(), want) })):
			t.Errorf("%s: restored or open with %v; want it open saying each of %q", test.name, err, test.open)
		}
	}
}

// TestRestorationReplaysTheFiledAllowanceOnce holds a target that names its filing (Target.Record, Target.Digest) to
// that filing alone (linux-evidence/filing). A load read six times near 100 ms from dropped files and then 130 ms files
// a decline whose target is its reference's level and allowance, once; later readings widen what the cell's readings
// allow. A reading at the target is back, and one a step past it is not, whatever later readings would allow: the
// allowance stands in the target once. The same reading, faster still, does not restore a target whose filing is
// published with other bytes, is not published, or files no decline of it at its value, though a decline or a reading of
// the same value stands elsewhere in the history; a target that names no filing is read from the history as before.
func TestRestorationReplaysTheFiledAllowanceOnce(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "filed allowance model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "filed allowance environment")
	scope := testutil.ArtifactID(t, artifact.KindRecipe, "filed allowance recipe")
	// record is the record named name whose row's load from dropped files reads value, from an attempt of its own.
	record := func(name string, value float64) Record {
		row := Row{Model: model, Name: "filed allowance", Task: recipe.TaskImageGen, Cells: map[metric.Name]Cell{}}
		for _, column := range metric.Columns {
			row.Cells[column] = gap("not read by this test")
		}
		row.Cells[metric.Load] = Cell{Value: value, Unit: "ms", Environment: environment, Start: runrecord.LoadStartDropped,
			Contract: Contract{Metric: "load phase", Origin: originServing, Scope: scope}, Source: testutil.ArtifactID(t, artifact.KindEvidence, "filed allowance "+name)}
		return Record{Name: name, Digest: name + " bytes", Rows: []Row{row}}
	}
	var records []Record
	for index, value := range []float64{100, 101, 99, 100, 102, 100, 130, 128, 92, 127} {
		records = append(records, record(fmt.Sprintf("record %d", index), value))
	}
	reference := Reference(History{records: records[:7]})
	gaps := slices.DeleteFunc(records[6].Gaps(reference), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	referenced := reference.Rows[0].Cells[metric.Load]
	if len(gaps) != 1 || gaps[0].Target != referenced.Value+referenced.allowed {
		t.Fatalf("130 ms after six readings near 100 ms files %+v; want one decline to %g, its reference's level and allowance", gaps, referenced.Value+referenced.allowed)
	}
	key, filed := gaps[0].Key, Target{Value: gaps[0].Target, Record: records[6].Name, Digest: records[6].Digest}
	past := math.Nextafter(filed.Value, math.Inf(1))
	if later := Reference(History{records: append(slices.Clone(records), record("now", past))}).Rows[0].Cells[metric.Load]; later.allowed <= past-filed.Value {
		t.Fatalf("the later readings allow %g; want more than the step past the target, %g", later.allowed, past-filed.Value)
	}
	// The absolute target survives a driver change. A result on the new
	// machine must meet it exactly on the same request and load start.
	current := record("current", filed.Value).Rows
	check := func(c Cell, met bool) {
		t.Helper()
		current[0].Cells[metric.Load] = c
		err := History{records: records}.Restored(current, map[string]Target{key: filed})
		if (err == nil) != met {
			t.Fatalf("filed limit for %g ms on %s: %v, want met %t", c.Value, c.Driver, err, met)
		}
	}
	c := current[0].Cells[metric.Load]
	c.Environment = testutil.ArtifactID(t, artifact.KindEvidence, "current environment")
	c.CodeCommit, c.Driver = "current code", "current driver"
	check(c, true)
	c.Value = past
	check(c, false)
	c.Value, c.Start = filed.Value, runrecord.LoadStartResident
	check(c, false)
	c.Start, c.Policy = runrecord.LoadStartDropped, testutil.ArtifactID(t, artifact.KindProfile, "different policy")
	check(c, false)

	republished := slices.Clone(records)
	republished[6].Digest = "other bytes"
	before := Target{Value: filed.Value, Record: records[5].Name, Digest: records[5].Digest}
	for _, test := range []struct {
		name    string
		history []Record
		target  Target
		now     float64
		open    string
	}{
		{"a reading at the filed target", records, filed, filed.Value, ""},
		{"a reading a step past it", records, filed, past, "not back at its restoration target"},
		{"the filing published again with other bytes", republished, filed, referenced.Value, "is published as sha256 other bytes, not as the sha256 record 6 bytes it was filed from"},
		{"a filing no record holds", records, Target{Value: filed.Value, Record: "gone", Digest: "gone bytes"}, referenced.Value, "the record that filed it, gone, is not published"},
		{"a filing that files no decline of it", records, before, referenced.Value, fmt.Sprintf("the record that filed it, record 5, files no decline of it at %g", filed.Value)},
		{"a target that names no filing", records, Target{Value: filed.Value}, filed.Value, ""},
	} {
		err := History{records: test.history}.Restored(record("now", test.now).Rows, map[string]Target{key: test.target})
		switch {
		case test.open == "" && err != nil:
			t.Errorf("%s: not restored: %v", test.name, err)
		case test.open != "" && (err == nil || !strings.Contains(err.Error(), key+" is open: ") || !strings.Contains(err.Error(), test.open)):
			t.Errorf("%s: restored or open with %v; want it open saying %q", test.name, err, test.open)
		}
	}
}
