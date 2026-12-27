package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestFailedCheckNeverSwaps holds the verdict to its rule: every check runs
// and reports, one failure or no check at all refuses, a refusal never
// reaches the swap, and a clean verdict swaps only when asked.
func TestFailedCheckNeverSwaps(t *testing.T) {
	ran := 0
	verdicts := runChecks([]namedCheck{
		{"first", func() error { ran++; return errors.New("no successful gate attempt") }},
		{"second", func() error { ran++; return nil }},
	})
	if ran != 2 || verdicts[0].Passed || verdicts[0].Detail == "" || !verdicts[1].Passed {
		t.Fatalf("checks ran=%d verdicts=%+v", ran, verdicts)
	}
	swaps := 0
	swap := func() (string, error) { swaps++; return "superseded", nil }
	for _, refused := range [][]check{verdicts, nil} {
		result := receipt{OperationProof: overgodb.OperationProof{Checks: refused}}
		if err := conclude(&result, true, swap); err == nil || result.Passed || result.Swapped || swaps != 0 {
			t.Fatalf("refused verdict %+v: err=%v result=%+v swaps=%d", refused, err, result, swaps)
		}
	}
	clean := receipt{OperationProof: overgodb.OperationProof{Checks: []check{{Name: "only", Passed: true}}}}
	if err := conclude(&clean, false, swap); err != nil || !clean.Passed || clean.Swapped || swaps != 0 {
		t.Fatalf("clean verdict without -swap: err=%v result=%+v swaps=%d", err, clean, swaps)
	}
	if err := conclude(&clean, true, swap); err != nil || !clean.Swapped || clean.Superseded != "superseded" || swaps != 1 {
		t.Fatalf("clean verdict with -swap: err=%v result=%+v swaps=%d", err, clean, swaps)
	}
}

// TestProofCommitsUnderThisCommandsCapability binds the command's producer
// to the store's table: the proof it builds is admitted through its own
// capability and refused to the plain door, so a mismatch between the two
// names cannot wait for a real candidate to surface.
func TestProofCommitsUnderThisCommandsCapability(t *testing.T) {
	store := overgodbtest.Create(t, filepath.Join(t.TempDir(), "store"))
	proof := overgodb.OperationProof{Checks: []check{{Name: "only", Passed: true}}}
	proof.Verdict()
	batch := testcheck.Must(proof.Batch(t.Context(), store))(t)
	if _, err := store.Commit(t.Context(), batch); !errors.Is(err, overgodb.ErrProducerRefused) {
		t.Fatalf("the plain door admitted a proof: %v", err)
	}
	if _, err := store.CommitAs(t.Context(), producer(), batch); err != nil {
		t.Fatalf("this command's capability was refused its own proof: %v", err)
	}
}

// TestFailedReplacementKeepsTheLivePath holds a rebuilt store to the one
// cutover precheck owns. A rebuild whose consumer checks refuse it never
// replaces the store in service, and a destination that already holds a store
// is refused before anything is written to it. The swap renames the whole
// store, so the rebuilt journal goes into service with the blobs it
// externalized; a swap whose candidate cannot take the live path restores the
// live store, and one over an occupied superseded path never starts.
func TestFailedReplacementKeepsTheLivePath(t *testing.T) {
	base := t.TempDir()
	live, candidate := dataroot.ForBase(base).Store, filepath.Join(base, "overgodb-store.candidate")
	t.Setenv(dataroot.Env, base)
	contents := []artifact.Content{
		textContent(t, "held inline in the journal"),
		textContent(t, strings.Repeat("held in a blob ", 1<<10)),
	}
	store := testcheck.Must(overgodb.Create(live))(t)
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "cutover/fixture", Contents: contents}); err != nil {
		t.Fatal(err)
	}
	original, _ := store.Head()
	testcheck.NoError(t, store.Close())
	// serves opens the store at root and requires head and every content.
	serves := func(root string, head artifact.CommitID, extra ...artifact.Content) {
		t.Helper()
		store, err := overgodb.OpenReadOnly(root)
		if err != nil {
			t.Fatalf("%s does not open: %v", root, err)
		}
		defer store.Close()
		if got, _ := store.Head(); got != head {
			t.Fatalf("%s is at head %s, want %s", root, got, head)
		}
		for _, content := range append(contents, extra...) {
			got, found, err := artifact.ReadContent(t.Context(), store, content.Descriptor.ID)
			if err != nil || !found || !bytes.Equal(got.Data, content.Data) {
				t.Fatalf("%s does not serve %s: found=%t %v", root, content.Descriptor.ID, found, err)
			}
		}
	}
	// A checkout that holds no overgodb command fails the published-chains check.
	rebuildArgs := []string{"rebuild", "-destination", candidate, "-checkout", t.TempDir(), "-swap"}
	if err := runSubcommand(rebuildArgs); err == nil || !strings.Contains(err.Error(), "nothing was swapped") {
		t.Fatalf("a refused rebuild = %v, want nothing swapped", err)
	}
	serves(live, original)
	rebuilt := testcheck.Must(overgodb.OpenReadOnly(candidate))(t)
	head, _ := rebuilt.Head()
	testcheck.NoError(t, rebuilt.Close())
	if err := runSubcommand(rebuildArgs[:len(rebuildArgs)-1]); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("a rebuild into an existing store = %v", err)
	}
	serves(candidate, head)
	t.Run("completed writer invalidates the candidate", func(t *testing.T) {
		changing, stale := filepath.Join(base, "changing"), filepath.Join(base, "stale")
		for _, destination := range []string{changing, stale} {
			if _, err := overgodb.CloneStore(live, destination); err != nil {
				t.Fatal(err)
			}
		}
		writer := testcheck.Must(overgodb.Create(changing))(t)
		tail := textContent(t, "acknowledged after the candidate snapshot")
		newer, err := writer.Commit(t.Context(), artifact.Batch{Key: "cutover/newer", Contents: []artifact.Content{tail}})
		testcheck.NoError(t, errors.Join(err, writer.Close()))
		if _, err := overgodb.ReplaceStore(t.Context(), changing, stale, original.String()); err == nil {
			t.Fatal("a candidate built before an acknowledged write replaced the live store")
		}
		serves(changing, newer, tail)
		serves(stale, original)
	})
	if _, err := overgodb.ReplaceStore(t.Context(), live, filepath.Join(base, "absent"), original.String()); err == nil {
		t.Fatal("a swap without a candidate succeeded")
	}
	serves(live, original)
	superseded, err := overgodb.ReplaceStore(t.Context(), live, candidate, original.String())
	if err != nil || filepath.Base(superseded) != "overgodb-store.superseded-"+original.String()[:12] {
		t.Fatalf("swap = (%q, %v)", superseded, err)
	}
	serves(live, head)
	serves(superseded, original)
	testcheck.NoError(t, os.Mkdir(candidate, 0o755))
	if _, err := overgodb.ReplaceStore(t.Context(), live, candidate, original.String()); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("swap over an occupied superseded path = %v", err)
	}
	serves(live, head)
}

// textContent is a plain-text evidence content holding text.
func textContent(t *testing.T, text string) artifact.Content {
	t.Helper()
	data := []byte(text)
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
	return artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: "text/plain"}, Data: data}
}

func TestRestoreDrillFromOlderSeal(t *testing.T) {
	base := t.TempDir()
	t.Setenv(dataroot.Env, base)
	live, backups := dataroot.ForBase(base).Store, filepath.Join(base, "backups")
	ctx := t.Context()
	store := testcheck.Must(overgodb.Create(live))(t)
	commit := func(key string, contents ...artifact.Content) artifact.CommitID {
		return testcheck.Must(store.Commit(ctx, artifact.Batch{Key: key, Contents: contents}))(t)
	}
	contents := []artifact.Content{textContent(t, "inline"), textContent(t, strings.Repeat("blob", 1<<15))}
	commit("first", contents[0])
	older := testcheck.Must(sealBackup(ctx, live, backups))(t)
	sealed := commit("sealed", contents[1])
	testcheck.Must(store.Snapshot(ctx))(t)
	newest := testcheck.Must(sealBackup(ctx, live, backups))(t)
	current := commit("later", textContent(t, "only at live head"))
	testcheck.NoError(t, store.Close())
	candidate := filepath.Join(base, "scratch")
	if _, err := precheck(ctx, live, newest, base, candidate); err == nil || !strings.Contains(err.Error(), "store in service") {
		t.Fatalf("ordinary precheck accepted an older seal or failed for another reason: %v", err)
	}
	run := func(dest string, extra ...string) error {
		return runSubcommand(append([]string{"precheck", "-checkout", base, "-restore", "-backups", backups, "-candidate", dest}, extra...))
	}
	// Read the command's receipt independently of its internal types.
	out := testcheck.Must(os.CreateTemp(base, "receipt"))(t)
	func() {
		defer func(saved *os.File) { os.Stdout = saved }(os.Stdout)
		os.Stdout = out
		testcheck.NoError(t, run(candidate))
	}()
	testcheck.NoError(t, out.Close())
	var result struct {
		Backup  string `json:"backup"`
		Swapped bool   `json:"swapped"`
		Passed  bool   `json:"passed"`
		Restore struct {
			Newer   int      `json:"newer_live_commits"`
			Checked int      `json:"verified_blobs"`
			Same    bool     `json:"same_volume_as_store"`
			Age     *float64 `json:"seal_age_seconds"`
		} `json:"restore"`
	}
	data := testcheck.Must(os.ReadFile(out.Name()))(t)
	testcheck.NoError(t, json.Unmarshal(data, &result))
	r := result.Restore
	if result.Backup != newest || result.Swapped || !result.Passed || r.Newer != 1 || r.Checked == 0 || !r.Same || r.Age == nil || *r.Age < 0 {
		t.Fatalf("restore report %s", data)
	}
	opens := func(root string, want artifact.CommitID) {
		t.Helper()
		s := testcheck.Must(overgodb.OpenReadOnly(root))(t)
		defer s.Close()
		if head, _ := s.Head(); head != want {
			t.Fatalf("%s: head %s, want %s", root, head, want)
		}
		for _, content := range contents {
			got, found, err := artifact.ReadContent(ctx, s, content.Descriptor.ID)
			if err != nil || !found || !bytes.Equal(got.Data, content.Data) {
				t.Fatalf("%s: %s found=%t: %v", root, content.Descriptor.ID, found, err)
			}
		}
	}
	opens(candidate, sealed)
	partial := older + ".partial"
	testcheck.NoError(t, os.Rename(older, partial))
	refuse := func(dest string, extra ...string) {
		t.Helper()
		if err := run(dest, extra...); err == nil {
			t.Fatalf("accepted %s %v", dest, extra)
		}
	}
	rejected := filepath.Join(base, "rejected")
	refuse(rejected, "-backup", partial)
	refuse(live)
	refuse(filepath.Join(live, "nested"))
	refuse(candidate)
	refuse(rejected, "-swap")
	refuse(filepath.Join(newest, "nested"))
	segments := testcheck.Must(filepath.Glob(filepath.Join(newest, "segments", "*.segment")))(t)
	if len(segments) == 0 {
		t.Fatal("missing sealed journal")
	}
	segment := testcheck.Must(os.ReadFile(segments[0]))(t)
	testcheck.NoError(t, os.Truncate(segments[0], int64(len(segment)-1)))
	refuse(rejected, "-backup", newest)
	testcheck.NoError(t, os.WriteFile(segments[0], segment, 0600))
	files := testcheck.Must(filepath.Glob(filepath.Join(newest, "blobs", "*", "*", contents[1].Descriptor.ID.DigestHex())))(t)
	if len(files) != 1 {
		t.Fatalf("backup blob %v", files)
	}
	testcheck.NoError(t, os.WriteFile(files[0], make([]byte, len(contents[1].Data)), 0600))
	refuse(rejected, "-backup", newest)
	if _, err := os.Stat(rejected); !os.IsNotExist(err) {
		t.Fatalf("invalid candidate published: %v", err)
	}
	opens(candidate, sealed)
	opens(live, current)
}
