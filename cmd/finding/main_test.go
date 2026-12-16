package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/finding"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestRecordFindingRequiresVerifierAndUsesTypedStore(t *testing.T) {
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Store, 0o755))
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	base := []string{
		"-title", "stale ranking document", "-severity", "high",
		"-owner", "docs/report.md", "-evidence", "report ranks a completed gate defect",
		"-closure", "bind the report to generated evidence",
	}
	if err := runArgs(base, &bytes.Buffer{}); err == nil {
		t.Fatal("finding without failable check was recorded")
	}
	var output bytes.Buffer
	testcheck.NoError(t, runArgs(append(base, "-check", "go test ./cmd/gate -run '^TestDocFreshness$'"), &output))
	if !strings.Contains(output.String(), "FINDING parked: evidence:sha256:") {
		t.Fatalf("output = %q", output.String())
	}
	store := overgodbtest.Create(t, roots.Store)
	result := testcheck.Must(store.Query(t.Context(), overgodb.Query{
		Kind: artifact.KindEvidence, MaxResults: 100, Projection: overgodb.ProjectArtifacts,
	}))(t)
	found := false
	for _, descriptor := range result.Artifacts {
		if descriptor.MediaType != finding.MediaType {
			continue
		}
		content, ok, err := artifact.ReadContent(t.Context(), store, descriptor.ID)
		if err != nil || !ok {
			t.Fatalf("finding content: ok=%v err=%v", ok, err)
		}
		document, err := finding.Parse(content.Data)
		if err != nil || document.FailableCheck == "" || len(document.Lineage()) != 2 {
			t.Fatalf("typed finding = %+v err=%v", document, err)
		}
		found = true
	}
	if !found {
		t.Fatal("typed finding not stored")
	}
}

func TestLeftOutCleanCheckFailsWhenDirtyAndPassesWhenClean(t *testing.T) {
	repo := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = repo
		cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	runGit("init", "-q")
	testcheck.WriteTextFile(t, repo, "tracked.go", "package p\n")
	runGit("add", "tracked.go")
	runGit("commit", "-q", "-m", "init")
	t.Chdir(repo)

	if err := runArgs([]string{"-clean", "tracked.go"}, &bytes.Buffer{}); err != nil {
		t.Fatalf("clean tracked file failed -clean: %v", err)
	}
	testcheck.WriteTextFile(t, repo, "tracked.go", "package p\n// dirty\n")
	if err := runArgs([]string{"-clean", "tracked.go"}, &bytes.Buffer{}); err == nil {
		t.Fatal("dirty tracked file passed -clean; want failure while dirty")
	}
	testcheck.WriteTextFile(t, repo, "untracked.go", "package p\n")
	if err := runArgs([]string{"-clean", "untracked.go"}, &bytes.Buffer{}); err == nil {
		t.Fatal("untracked file passed -clean; want failure while dirty")
	}
	testcheck.NoError(t, os.Remove(filepath.Join(repo, "untracked.go")))
	if err := runArgs([]string{"-clean", "untracked.go"}, &bytes.Buffer{}); err != nil {
		t.Fatalf("removed untracked file failed -clean: %v", err)
	}
}

func parkFindings(t *testing.T, titles ...string) (string, []artifact.ID) {
	t.Helper()
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Store, 0o755))
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	var ids []artifact.ID
	for _, title := range titles {
		var output bytes.Buffer
		testcheck.NoError(t, runArgs([]string{"-title", title, "-severity", "high", "-owner", "internal/x", "-evidence", "seen",
			"-closure", "fix it", "-check", "go test ./internal/x"}, &output))
		parked, found := strings.CutPrefix(strings.TrimSpace(output.String()), "FINDING parked: ")
		if !found {
			t.Fatalf("parking %q said %q", title, output.String())
		}
		ids = append(ids, testcheck.Must(artifact.ParseID(parked))(t))
	}
	return roots.Store, ids
}

// TestOneResolutionDisposesEveryFindingItProves checks every named finding
// before publishing any of the dispositions that share a proof.
func TestOneResolutionDisposesEveryFindingItProves(t *testing.T) {
	root, ids := parkFindings(t, "first failure", "second failure", "third failure")
	first, second, third := ids[0], ids[1], ids[2]
	var output bytes.Buffer
	testcheck.NoError(t, runArgs([]string{"-close", first.String(), "-close", second.String(), "-resolution", "the recipe's newest success"}, &output))
	if lines := strings.Split(strings.TrimSpace(output.String()), "\n"); len(lines) != 2 ||
		!strings.HasPrefix(lines[0], "FINDING closed: "+first.String()) || !strings.HasPrefix(lines[1], "FINDING closed: "+second.String()) {
		t.Fatalf("closing two findings said %q", output.String())
	}
	for _, refused := range [][]string{
		{"-close", third.String(), "-close", first.String(), "-resolution", "again"},
		{"-close", third.String(), "-close", third.String(), "-resolution", "twice"},
	} {
		if err := runArgs(refused, &bytes.Buffer{}); err == nil {
			t.Fatalf("finding %v published a disposition", refused)
		}
	}
	store := overgodbtest.Create(t, root)
	for id, want := range map[artifact.ID]bool{first: true, second: true, third: false} {
		if _, disposed, err := finding.Disposition(t.Context(), store, id); err != nil || disposed != want {
			t.Errorf("finding %s disposed = %v, %v; want %v", id, disposed, err, want)
		}
	}
}

// TestDispositionBatchResumesOnlyMatchingResolutions simulates interruption
// after the first durable commit, then repeats the original command twice.
func TestDispositionBatchResumesOnlyMatchingResolutions(t *testing.T) {
	root, ids := parkFindings(t, "first failure", "second failure")
	ctx := t.Context()
	names := []string{ids[0].String(), ids[1].String()}
	const proof = "verified by the same later attempt"
	store := testcheck.Must(overgodb.Open(root))(t)
	_, batches, err := dispositionBatches(ctx, store, names, finding.StatusClosed, proof)
	testcheck.NoError(t, err)
	testcheck.Must(store.Commit(ctx, batches[0]))(t)
	first, found, err := finding.Disposition(ctx, store, ids[0])
	testcheck.NoError(t, err)
	if !found {
		t.Fatal("first disposition missing before retry")
	}
	_, before := store.Head()
	testcheck.NoError(t, store.Close())

	// Put the uncommitted member first so a late conflict must stop it too.
	args := []string{"-close", names[1], "-close", names[0], "-resolution", proof}
	for _, change := range [][]string{{"-status", "refuted"}, {"-resolution", "different proof"}} {
		var output bytes.Buffer
		if err := runArgs(append(args, change...), &output); err == nil || output.Len() != 0 {
			t.Fatalf("retry with %v returned %v and printed %q", change, err, output.String())
		}
	}
	store = testcheck.Must(overgodb.Open(root))(t)
	if _, after := store.Head(); after != before {
		t.Fatalf("conflicting retries wrote %d commits", after-before)
	}
	testcheck.NoError(t, store.Close())

	args[1], args[3] = names[0], names[1]
	var resumed, replayed bytes.Buffer
	testcheck.NoError(t, runArgs(args, &resumed))
	testcheck.NoError(t, runArgs(args, &replayed))
	store = overgodbtest.Create(t, root)
	if _, after := store.Head(); after != before+1 {
		t.Fatalf("retries wrote %d commits, want only the missing one", after-before)
	}
	var want bytes.Buffer
	for i, id := range ids {
		got, found, err := finding.Disposition(ctx, store, id)
		if err != nil || !found || got.Status != finding.StatusClosed || i == 0 && got.ID != first.ID {
			t.Fatalf("disposition for %s = %+v, found %t, err %v", id, got, found, err)
		}
		want.WriteString("FINDING closed: " + names[i] + " -> " + got.ID.String() + "\n")
	}
	if resumed.String() != want.String() || replayed.String() != want.String() {
		t.Fatalf("resume %q and replay %q, want %q", resumed.String(), replayed.String(), want.String())
	}
}
