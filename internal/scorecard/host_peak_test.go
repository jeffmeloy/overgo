package scorecard

import (
	"encoding/json"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Exercise the persisted observation and scorecard formats, including
// older observations whose resources have no host reading or method.
func TestPeakHostMemoryUsesComparableRuns(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "host-peak")
	testutil.PublishArtifact(t, store, model)
	forecast := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, model))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "host-peak", forecast))
	env := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	testcheck.NoError(t, env.Publish(ctx, store, "host-peak"))
	request := testutil.ArtifactID(t, artifact.KindProfile, "first request")
	another := testutil.ArtifactID(t, artifact.KindProfile, "different request")
	const method = "recipe through first request, getrusage(RUSAGE_SELF).ru_maxrss, process lifetime, children excluded, bytes"
	const device = 1234
	var started int64
	attempt := func(bytes uint64, protocol string, input artifact.ID, sized bool) artifact.ID {
		t.Helper()
		started++
		o := runrecord.ServingObservation{Model: model, Recipe: forecast.ID, Environment: env.ID, Task: forecast.Task,
			StartedUnixNS: started, MeasuredNS: 2, Outcome: runrecord.OutcomeSucceeded, UserSize: sized,
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: 1}}}
		resources := map[string]any{"peak_device_bytes": device}
		if bytes != 0 {
			resources["peak_host_bytes"] = bytes
		}
		if protocol != "" {
			resources["host_peak_method"] = protocol
		}
		if input.Valid() {
			resources["host_peak_request"] = input
		}
		wire := testcheck.Must(json.Marshal(resources))(t)
		testcheck.NoError(t, json.Unmarshal(wire, &o.Resources))
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, o))(t).ID
	}
	read := func() (Record, []Cell) {
		t.Helper()
		card := testcheck.Must(Build(ctx, store))(t)
		var row struct {
			HostPeaks []Cell `json:"host_peaks"`
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(card.Rows[0]))(t), &row))
		if len(row.HostPeaks) == 0 {
			t.Fatal("scorecard omitted the host memory reading")
		}
		return card, row.HostPeaks
	}
	previous := attempt(100, method, request, false)
	attempt(200, "sampled current RSS", request, false)
	attempt(300, method, another, false)
	sized := attempt(400, method, request, true)
	peak := testcheck.Must(processmeasure.SelfPeakWorkingSet())(t)
	if peak == 0 {
		t.Fatal("no RSS high-water mark for this process")
	}
	latest := attempt(peak, method, request, false)
	card, peaks := read()
	host := peaks[0]
	if !host.Measured() || host.Value != float64(peak) || host.Source != latest || host.Unit != "bytes" ||
		host.Contract.Protocol != method || host.Contract.Comparison != request || host.Environment != env.ID ||
		!slices.Equal(host.RepeatSources, []artifact.ID{latest, previous}) || !slices.Equal(host.Repeats, []float64{float64(peak), 100}) {
		t.Fatalf("host peak %d bytes and its matching prior reading only, got %+v", peak, host)
	}
	t.Logf("measured process peak %d bytes", peak)
	if len(peaks) != 2 || !peaks[1].AtUserSize() || peaks[1].Source != sized || peaks[1].Value != 400 {
		t.Fatalf("user-size request lost its separate peak: %+v", peaks)
	}
	if gpu := card.Rows[0].Cells[metric.PeakMemory]; gpu.Value != device || len(gpu.Repeats) != 4 {
		t.Fatalf("host contract changed the device series: %+v", gpu)
	}
	attempt(500, "sampled current RSS", request, false)
	_, changed := read()
	if changed[0].Contract.measures(host.Contract) || !slices.Equal(changed[0].Repeats, []float64{500, 200}) {
		t.Fatalf("another method compared with the process high-water mark: %+v", changed[0])
	}
	for _, missing := range []struct {
		bytes   uint64
		method  string
		request artifact.ID
	}{{0, method, request}, {600, "", request}, {700, method, artifact.ID{}}, {0, "", artifact.ID{}}} {
		attempt(missing.bytes, missing.method, missing.request, false)
		unknown, absent := read()
		if absent[0].Measured() || absent[0].Value != 0 || absent[0].Source.Valid() {
			t.Fatalf("missing host evidence became a reading: %+v", absent)
		}
		if !reflect.DeepEqual(unknown.Gaps(&card), card.Gaps(&card)) {
			t.Fatalf("a missing host reading changed the gaps: %+v", unknown.Gaps(&card))
		}
	}
}
