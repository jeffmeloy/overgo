package landing

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// recordFalls writes, into the checkout at root, the record of a landing that landed after falling landed bytes of
// free space and of a measurement run that fell measured, which the space floor reads.
func recordFalls(t *testing.T, root string, landed, measured uint64) {
	t.Helper()
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	started := time.Now().Add(-time.Hour)
	run := spent{Reference: "earlier/do", Started: started, Ended: started.Add(time.Minute), Outcome: outcomeLanded, Kind: kindCommit, Fall: landed}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(root, processlock.StateDirectory, processlock.LandingWaits.Name()), []spent{run}, clioptions.PrivateFileMode))
	measurement := plan.MeasurementRun{Commit: "earlier", Started: started, Ended: started.Add(time.Minute), Fall: measured}
	testcheck.NoError(t, jsonfile.Write(processlock.MeasurementRun.Path(trunkAt(t, root)), measurement, clioptions.PrivateFileMode))
}

// TestTheSpaceFloorIsTheGreatestLandedFallOfTheCampaign holds the space floor to what runs recorded they needed: no
// figure measured by hand (space-record/do), and no one landing's fall alone (space-week/do), where the last landing's
// let a change to the plan set the floor at 0.0 GiB on 2026-11-16. The campaign began a day ago, at the commit its plan
// stamps as its baseline (no-magic-numbers/delivery: its window had been a typed week). Of five landings, one that landed
// eight days ago after falling 20 GiB, before the campaign, one that landed after falling 3 GiB, one after 5 GiB, a change
// to the plan that landed after falling almost nothing, and a newest one refused after falling 9 GiB, the floor reads 5
// GiB, the greatest a landing that landed fell in the campaign, beside the last measurement run's 7 GiB: a preflight with
// a byte less than their sum free is refused at space naming both falls, and one with their sum passes. A run records
// its own fall: a watch over a write of 64 MiB reads at least that fall.
func TestTheSpaceFloorIsTheGreatestLandedFallOfTheCampaign(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	began := exec.Command("git", "-C", fixture.repo, "commit", "-q", "--allow-empty", "-m", "the campaign begins")
	began.Env = append(os.Environ(), "GIT_COMMITTER_DATE="+time.Now().Add(-24*time.Hour).Format(time.RFC3339))
	if output, err := began.CombinedOutput(); err != nil {
		t.Fatalf("git commit: %v: %s", err, output)
	}
	document := testcheck.Must(plan.Load(fixture.planPath()))(t)
	document.Baseline = &plan.CampaignSize{Commit: fixture.git("rev-parse", "HEAD")}
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.git("commit", "-q", "-am", "the campaign's baseline")
	fixture.write("a.txt", "changed\n")
	recordFalls(t, fixture.repo, 3*gibibyte, 7*gibibyte)
	record := filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingWaits.Name())
	var runs []spent
	testcheck.NoError(t, jsonfile.Decode(record, &runs))
	now := time.Now()
	landed := func(reference string, ago time.Duration, fall uint64) spent {
		return spent{Reference: reference, Started: now.Add(-ago), Ended: now.Add(-ago + time.Minute), Outcome: outcomeLanded, Kind: kindCommit, Fall: fall}
	}
	refused := landed("newest/do", 10*time.Minute, 9*gibibyte)
	refused.Outcome = "test"
	runs = append(runs, landed("aged/do", 8*24*time.Hour, 20*gibibyte), landed("newer/do", 30*time.Minute, 5*gibibyte),
		landed("plan/do", 20*time.Minute, 1<<20), refused)
	testcheck.NoError(t, jsonfile.Write(record, runs, clioptions.PrivateFileMode))
	floor := uint64(12 * gibibyte)

	for _, free := range []uint64{floor - 1, floor} {
		var log bytes.Buffer
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &log, Preflight: true,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n"),
			Free:    func(string) (uint64, error) { return free, nil }})
		switch below := free < floor; {
		case below && (err == nil || !strings.Contains(err.Error(), "land: space:") || !strings.Contains(err.Error(), "a landing in the campaign fell at most 5.0 GiB") ||
			!strings.Contains(err.Error(), "the last measurement run 7.0 GiB")):
			t.Errorf("a preflight with %d bytes free ended as %v; want it refused at space below the floor of the falls recorded, 5 and 7 GiB", free, err)
		case !below && (err != nil || !strings.Contains(log.String(), fmt.Sprintf("floor %.1f GiB", float64(floor)/gibibyte))):
			t.Errorf("a preflight with the floor of %d bytes free ended as %v, saying:\n%s", free, err, log.String())
		}
	}

	directory := t.TempDir()
	if free, err := VolumeFree(directory); err != nil || free == 0 {
		t.Fatalf("VolumeFree(%s) = %d, %v; want positive bytes", directory, free, err)
	}
	written := filepath.Join(directory, "written")
	const startFree, size uint64 = 100 << 20, 64 << 20
	sawWrite := make(chan struct{})
	var markWrite sync.Once
	freeReader := func(string) (uint64, error) {
		if _, err := os.Stat(written); err == nil {
			markWrite.Do(func() { close(sawWrite) })
			return startFree - size, nil
		}
		return startFree, nil
	}
	_, stop, err := WatchFall(directory, freeReader)
	testcheck.NoError(t, err)
	testcheck.NoError(t, os.WriteFile(written, []byte("allocated"), 0o600))
	<-sawWrite
	testcheck.NoError(t, os.Remove(written))
	if fall := testcheck.Must(stop())(t); fall != size {
		t.Errorf("a watch over a temporary write of %d bytes read a fall of %d bytes; want %d", size, fall, size)
	}
}

// TestLandingSpaceCountsOwnWrittenBytes verifies SQA-565: watchWritten counts
// the exact logical bytes written inside the landing's directories (even for
// all-zero payloads on compressed btrfs or tmpfs), ignores writes outside its
// directories, and landing.Run records positive written bytes in spent.Fall.
func TestLandingSpaceCountsOwnWrittenBytes(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	gotmp := filepath.Join(root, "gotmp")
	testcheck.NoError(t, os.MkdirAll(gotmp, 0o700))

	written, stop, err := watchWritten(root, gotmp)
	testcheck.NoError(t, err)

	// Unrelated writes outside the landing's directory must not inflate the count.
	other := filepath.Join(t.TempDir(), "unrelated.bin")
	testcheck.NoError(t, os.WriteFile(other, make([]byte, 2<<20), 0o600))
	if got := written(); got != 0 {
		t.Fatalf("unrelated write outside landing dir recorded %d bytes; want 0", got)
	}

	// Zero-filled writes inside gotmp compress to ~0 blocks on btrfs/zstd but
	// must still be counted by their exact logical size, even after removal.
	const payload = 1 << 20
	tempFile := filepath.Join(gotmp, "zeros.bin")
	testcheck.NoError(t, os.WriteFile(tempFile, make([]byte, payload), 0o600))
	if peak := written(); peak < payload {
		t.Fatalf("written() during %d-byte zero write = %d; want >= %d", payload, peak, payload)
	}
	testcheck.NoError(t, os.Remove(tempFile))
	if finalPeak := testcheck.Must(stop())(t); finalPeak < payload {
		t.Fatalf("stop() after removing %d-byte write = %d; want >= %d", payload, finalPeak, payload)
	}

	// A real landing run records its own written bytes (>0) even with a constant Free reader.
	fixture := newRowFixture(t, map[string]string{"a.txt": "base\n", "internal/p/p.go": "// Package p is the fixture.\npackage p\n"})
	fixture.write("a.txt", "changed\n")
	var log bytes.Buffer
	_, err = Run(t.Context(), Options{
		Repo:    fixture.repo,
		Ref:     "row/do",
		Log:     &log,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n"),
		Free:    func(string) (uint64, error) { return 100 * gibibyte, nil },
	})
	testcheck.NoError(t, err)
	var runs []spent
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(fixture.repo, processlock.StateDirectory, processlock.LandingWaits.Name()), &runs))
	if len(runs) == 0 || runs[len(runs)-1].Fall == 0 {
		t.Fatalf("landed run recorded Fall=%d; want >0 from landing's own scratch writes", runs[len(runs)-1].Fall)
	}
}
