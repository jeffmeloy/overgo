package plan

import (
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestMeasurementReportShowsCellProgress holds the notice loop -status and plan -next both print of a run
// (MeasurementRunNotice) to the progress its cells phase recorded (SQA-776): on 2026-12-11 a cells phase ran 5h41m, 110
// of its cells ended and one measuring, and both said only "cells running since 10:59". The record is written as its
// JSON, as the phase's process leaves it. A running phase says its cells ended of all, those failed and the cell
// measuring since when; a cell measured again says its pass, the attempts its run holds of those a reading is read from
// and the attempts of their own its cells read of those that judge them. The failed tests the phase named stay beside
// the counts.
// A run that ended, and one whose process is gone, measures no cell: they keep the counts and say none measuring.
func TestMeasurementReportShowsCellProgress(t *testing.T) {
	t.Parallel()
	began := time.Date(2026, 12, 11, 15, 59, 12, 0, time.UTC)
	measuring := began.Add(5*time.Hour + 41*time.Minute)
	at := measuring.Local().Format("Jan 2 15:04 MST")
	record := func(process int, start int64, ended time.Time, cells string) string {
		t.Helper()
		trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		path := testcheck.Must(processlock.MeasurementRun.Place(trunk))(t)
		run := `{"commit":"9fc75293d000","process":` + strconv.Itoa(process) + `,"process_start":` + strconv.FormatInt(start, 10) + `,"started":"` + began.Format(time.RFC3339) + `"`
		if !ended.IsZero() {
			run += `,"ended":"` + ended.Format(time.RFC3339) + `"`
		}
		run += `,"phases":[{"name":"lanes","started":"` + began.Format(time.RFC3339) + `","ended":"` + began.Format(time.RFC3339) + `","passed":true},` +
			`{"name":"cells","started":"` + began.Format(time.RFC3339) + `","failed":["cell Qwen inference: the model did not load"],"cells":` + cells + `}]}`
		testcheck.NoError(t, os.WriteFile(path, []byte(run), 0o600))
		return MeasurementRunNotice(trunk)
	}
	first := `{"total":117,"done":36,"failed":1,"current":"LiveEdit video-user-size","current_started":"` + measuring.Format(time.RFC3339) + `"}`
	again := `{"total":117,"done":117,"failed":1,"current":"LiveEdit video-user-size","current_started":"` + measuring.Format(time.RFC3339) +
		`","pass":3,"attempts":{"held":2,"run_needs":3,"readings":4,"readings_need":5}}`
	for _, check := range []struct {
		name, notice string
		want, not    []string
	}{
		{"a first measuring", record(os.Getpid(), 0, time.Time{}, first),
			[]string{"cells running since ", ", 36 of 117 cells ended, 1 failed, measuring LiveEdit video-user-size since " + at, "failed: cell Qwen inference"}, []string{"again"}},
		{"a repeat", record(os.Getpid(), 0, time.Time{}, again),
			[]string{", 117 of 117 cells ended, 1 failed, measuring LiveEdit video-user-size again since " + at + ", pass 3, its run holding 2 of 3 attempts and its cells 4 of 5"}, nil},
		{"an ended run", record(os.Getpid(), 0, measuring.Add(time.Hour), first),
			[]string{", 36 of 117 cells ended, 1 failed", "; ended "}, []string{"measuring"}},
		// The record's process start is not this process's, so the process it names is gone.
		{"a run cut short", record(os.Getpid(), 1, time.Time{}, first),
			[]string{", 36 of 117 cells ended, 1 failed", "the run was cut short"}, []string{"measuring"}},
	} {
		for _, want := range check.want {
			if !strings.Contains(check.notice, want) {
				t.Errorf("%s reads %q, want %q in it", check.name, check.notice, want)
			}
		}
		for _, not := range check.not {
			if strings.Contains(check.notice, not) {
				t.Errorf("%s reads %q, want no %q in it", check.name, check.notice, not)
			}
		}
	}
}
