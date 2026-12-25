package plan

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestDataDigestTracksExternalDataChangesOnly verifies that DataDigest changes, and IsDataRead holds the path, when a
// file a test reads from the data root changes: its models, datasets, references, checkpoints, libraries and runtimes,
// and the records and readings beside its store. What runs write, scratch, scorecards, experiments and the store, and
// what no reader reads changes no digest, and of these only a recording under experiments is held by a pass that read it: the Video Effects runtime, clip-runtimes.json and upscale-reading.json had been
// held by no pass that read them (SQA-734).
func TestDataDigestTracksExternalDataChangesOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	modelFile := filepath.Join(root, "models", "demo", "weights.bin")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(modelFile), 0o755))
	testcheck.NoError(t, os.WriteFile(modelFile, []byte("abcd"), 0o600))

	first := testcheck.Must(DataDigest(root))(t)
	if first == "" {
		t.Fatal("DataDigest returned empty string for populated data root")
	}
	second := testcheck.Must(DataDigest(root))(t)
	if second != first {
		t.Fatalf("DataDigest unstable: %q != %q", second, first)
	}

	// What runs write, and what nothing reads (a store file whose reader is gone, a folder of copies no test opens),
	// must not invalidate recorded passes.
	for _, written := range []string{
		"scratch/tmp.bin",
		"scorecards/scorecard.json",
		"experiments/run/log.json",
		"overgodb-store/location-roots.json",
		"fixtures/attn_layer_golden.json",
	} {
		testcheck.WriteTextFile(t, root, written, "written")
		if after := testcheck.Must(DataDigest(root))(t); after != first {
			t.Errorf("DataDigest changed after %s was written: %q != %q", written, after, first)
		}
		if held, want := IsDataRead(root, filepath.Join(root, filepath.FromSlash(written))), strings.HasPrefix(written, "experiments/"); held != want {
			t.Errorf("IsDataRead holds %s: %t, want %t", written, held, want)
		}
	}

	// A writer may restore mtime after replacing bytes in place.
	before := testcheck.Must(os.Stat(modelFile))(t)
	file, listing := DataReadDigest(modelFile), DataReadDigest(filepath.Dir(modelFile))
	testcheck.NoError(t, os.WriteFile(modelFile, []byte("dcba"), 0600))
	testcheck.NoError(t, os.Chtimes(modelFile, before.ModTime(), before.ModTime()))
	if file == DataReadDigest(modelFile) || listing == DataReadDigest(filepath.Dir(modelFile)) || testcheck.Must(DataDigest(root))(t) == first {
		t.Fatal("a restored timestamp concealed new model bytes")
	}

	testcheck.NoError(t, os.WriteFile(modelFile, []byte("abcdef"), 0o600))
	later := time.Now().Add(2 * time.Second)
	testcheck.NoError(t, os.Chtimes(modelFile, later, later))
	afterEdit := testcheck.Must(DataDigest(root))(t)
	if afterEdit == first {
		t.Fatalf("DataDigest did not change after external model file changed: %q", afterEdit)
	}

	// Each input a test reads, added and then changed, invalidates the digest, and a read of it is held.
	previous := afterEdit
	for _, read := range []string{
		"models/demo/config.json",
		"datasets/clips/one.mp4",
		"references/fixtures/golden.json",
		"checkpoints/run/step.safetensors",
		"libraries/libcudnn.so.9",
		"runtimes/nvidia-vfx-0.1.0.1/libVideoFX.so",
		"clip-runtimes.json",
		"upscale-reading.json",
		"transcription_policy.json",
	} {
		for _, content := range []string{"first", "second"} {
			testcheck.WriteTextFile(t, root, read, content)
			if after := testcheck.Must(DataDigest(root))(t); after == previous {
				t.Errorf("DataDigest did not change after %s was written %q", read, content)
			} else {
				previous = after
			}
		}
		if !IsDataRead(root, filepath.Join(root, filepath.FromSlash(read))) {
			t.Errorf("IsDataRead does not hold %s, which a test's pass depends on", read)
		}
	}

	// Missing/empty base yields empty digest without error.
	if got := testcheck.Must(DataDigest(""))(t); got != "" {
		t.Fatalf("DataDigest(\"\") = %q, want empty", got)
	}
	if got := testcheck.Must(DataDigest(filepath.Join(root, "nonexistent")))(t); got != "" {
		t.Fatalf("DataDigest(nonexistent) = %q, want empty", got)
	}
}

// TestAdminTreesAreNotData holds a pass to the data root's data, a checkout's administration under its trees left out
// (SQA-752): a fetch that writes under a model's .git or a dataset's .cache changes no data digest, no read of either is
// held, and a model folder's listing a pass holds names neither, while a change to the data beside them still counts.
// Walked as data, 3,913 such files, 29.5% of models/, had been hashed into every digest, and 3,408 of the 18,903 data
// reads fc0a24612's test passes held were under them.
func TestAdminTreesAreNotData(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	model := filepath.Join(root, "models", "demo")
	testcheck.WriteTextFile(t, model, "model.safetensors", "weights")
	testcheck.WriteTextFile(t, model, ".git/lfs/objects/aa/weights", "weights")
	testcheck.WriteTextFile(t, root, "datasets/clips/.cache/huggingface/download/clip.mp4.metadata", "fetched")
	testcheck.WriteTextFile(t, root, "models/nested/source/train.py", "code")
	first := testcheck.Must(DataDigest(root))(t)
	listing := DataReadDigest(model)
	later := time.Now().Add(2 * time.Second)
	for _, written := range []string{
		"models/demo/.git/logs/HEAD",
		"models/demo/.git/lfs/objects/bb/weights",
		"models/nested/source/.git/HEAD",
		"datasets/clips/.cache/huggingface/download/clip.mp4.lock",
		"references/upstream/.git",
	} {
		testcheck.WriteTextFile(t, root, written, "a fetch")
		if after := testcheck.Must(DataDigest(root))(t); after != first {
			t.Errorf("DataDigest changed after %s was written", written)
		}
		if IsDataRead(root, filepath.Join(root, filepath.FromSlash(written))) {
			t.Errorf("IsDataRead holds %s, a checkout's administration", written)
		}
	}
	for _, administration := range []string{filepath.Join(model, ".git"), filepath.Join(root, "datasets", "clips", ".cache")} {
		testcheck.NoError(t, os.Chtimes(administration, later, later))
		if IsDataRead(root, administration) {
			t.Errorf("IsDataRead holds %s, a checkout's administration", administration)
		}
	}
	if after := DataReadDigest(model); after != listing {
		t.Errorf("a model folder's listing changed with its .git: %q != %q", after, listing)
	}
	testcheck.WriteTextFile(t, model, "README.md", "beside the weights")
	if testcheck.Must(DataDigest(root))(t) == first || DataReadDigest(model) == listing || !IsDataRead(root, filepath.Join(model, "README.md")) {
		t.Error("a file of the model's beside its administration was not held as data")
	}
}

// TestDataDigestFollowsSymlinks holds every digest of the data root to what its links name (SQA-924): a reference
// suite that links a model's weights and a model's folder, as the Wan reference links its model's, is held by the
// weights' size and time and by every file under the linked folder, its administration left out. A link had been held
// by its own name's size and time and nothing under a linked folder was read, so a changed or added target left
// DataDigest, TreeDigest, TreeReadDigest and a folder's DataReadDigest as they were and its credit carried. A link that
// names nothing is held as that, and a link back into the tree ends the walk.
func TestDataDigestFollowsSymlinks(t *testing.T) {
	t.Parallel()
	root, elsewhere := t.TempDir(), t.TempDir()
	wan := filepath.Join(elsewhere, "wan")
	testcheck.WriteTextFile(t, wan, "weights.bin", "ab")
	suite := filepath.Join(root, "references", "suite")
	testcheck.WriteTextFile(t, suite, "own.json", "{}")
	testcheck.WriteTextFile(t, elsewhere, "single.bin", "cd")
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "single.bin"), filepath.Join(suite, "linked_file.bin")))
	testcheck.NoError(t, os.Symlink(wan, filepath.Join(suite, "linked_dir")))
	testcheck.NoError(t, os.Symlink(filepath.Join(root, "references"), filepath.Join(suite, "back")))
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "later.bin"), filepath.Join(suite, "names_nothing")))
	digests := func() map[string]string {
		t.Helper()
		return map[string]string{
			"DataDigest":               testcheck.Must(DataDigest(root))(t),
			"TreeDigest":               testcheck.Must(TreeDigest(root, "references"))(t),
			"TreeReadDigest":           testcheck.Must(TreeReadDigest(suite))(t),
			"TreeReadDigest of a link": testcheck.Must(TreeReadDigest(filepath.Join(suite, "linked_dir")))(t),
			"DataReadDigest":           DataReadDigest(suite),
		}
	}
	// The suite's listing holds a folder in it, linked or not, by the folder's own size and time, which a file written
	// under it may or may not move: where it is not said to move, it is not asked.
	const listing = "DataReadDigest"
	moved := func(step string, before map[string]string, listed bool, names ...string) map[string]string {
		t.Helper()
		after := digests()
		for name, digest := range after {
			if changed, want := digest != before[name], slices.Contains(names, name); changed != want && (listed || name != listing) {
				t.Errorf("after %s, %s changed: %t, want %t", step, name, changed, want)
			}
		}
		return after
	}
	trees := []string{"DataDigest", "TreeDigest", "TreeReadDigest", "TreeReadDigest of a link"}
	held := moved("nothing", digests(), true)
	later := time.Now().Add(10 * time.Second)
	testcheck.WriteTextFile(t, elsewhere, "single.bin", "a longer file than it was")
	testcheck.NoError(t, os.Chtimes(filepath.Join(elsewhere, "single.bin"), later, later))
	held = moved("the linked file's target was rewritten", held, true, "DataDigest", "TreeDigest", "TreeReadDigest", listing)
	testcheck.WriteTextFile(t, wan, "weights.bin", "a longer file of the weights")
	testcheck.NoError(t, os.Chtimes(filepath.Join(wan, "weights.bin"), later, later))
	held = moved("a file under the linked folder was rewritten", held, false, trees...)
	testcheck.WriteTextFile(t, wan, "added.bin", "added")
	held = moved("a file was added under the linked folder", held, false, trees...)
	testcheck.WriteTextFile(t, wan, "deeper/config.json", "{}")
	held = moved("a file was added in a folder under the linked folder", held, false, trees...)
	testcheck.WriteTextFile(t, wan, ".git/lfs/objects/aa/weights", "a fetch")
	held = moved("the linked folder's administration was written", held, false)
	testcheck.WriteTextFile(t, elsewhere, "later.bin", "now there")
	held = moved("the file a link named came to be", held, true, "DataDigest", "TreeDigest", "TreeReadDigest", listing)
	testcheck.NoError(t, os.Symlink(filepath.Join(elsewhere, "never.bin"), filepath.Join(suite, "names_nothing_too")))
	moved("a link that names nothing was added", held, true, "DataDigest", "TreeDigest", "TreeReadDigest", listing)
}

// TestReadDigestBelowAFileIsAbsent checks optional metadata probes on a
// single-file checkpoint, then on a directory at that same path.
func TestReadDigestBelowAFileIsAbsent(t *testing.T) {
	t.Parallel()
	file := filepath.Join(t.TempDir(), "weights.safetensors")
	testcheck.NoError(t, os.WriteFile(file, []byte("weights"), 0600))
	child := filepath.Join(file, "nested", "config.json")
	for _, path := range []string{filepath.Join(file, "config.json"), child} {
		if stamp := testcheck.Must(TreeReadDigest(path))(t); stamp != "absent" || HeldReadDigest(path, stamp) != stamp {
			t.Fatalf("metadata under a file is %q", stamp)
		}
	}
	testcheck.NoError(t, os.Remove(file))
	testcheck.WriteTextFile(t, file, "nested/config.json", "{}")
	if HeldReadDigest(child, "absent") == "absent" {
		t.Fatal("missed metadata after replacing the file with a directory")
	}
	if _, err := TreeReadDigest(child + "\x00"); err == nil {
		t.Fatal("invalid path treated as optional metadata")
	}
}

// TestARuntimeIsHeldByItsLibraries holds RuntimeDigest to a program's own file and to each library its loader binds it
// to, however it is reached: a link to it reads as it does, a library replaced beside an unchanged program moves it, even
// after restoring its timestamp. A script is held by itself, a runtime's directory by the files under
// it, and one that is gone holds nothing. FFmpeg's scaler, which changed what a frame decodes to, is such a library.
func TestARuntimeIsHeldByItsLibraries(t *testing.T) {
	program := testcheck.Must(exec.LookPath("git"))(t)
	libraries := testcheck.Must(boundLibraries(testcheck.Must(filepath.EvalSymlinks(program))(t)))(t)
	at := slices.IndexFunc(libraries, func(path string) bool {
		return strings.Contains(filepath.Base(path), ".so") && !strings.HasPrefix(filepath.Base(path), "ld-")
	})
	if at < 0 {
		t.Fatalf("%s binds %q; want a library of its own", program, libraries)
	}
	folder := t.TempDir()
	copied := filepath.Join(folder, filepath.Base(libraries[at]))
	testcheck.NoError(t, os.WriteFile(copied, testcheck.Must(os.ReadFile(libraries[at]))(t), 0o755))
	stamp := testcheck.Must(os.Stat(copied))(t).ModTime()
	t.Setenv("LD_LIBRARY_PATH", folder)
	held := testcheck.Must(RuntimeDigest(program))(t)
	link := filepath.Join(t.TempDir(), "git")
	testcheck.NoError(t, os.Symlink(program, link))
	if linked := testcheck.Must(RuntimeDigest(link))(t); linked != held || HeldReadDigest(program, held) != held {
		t.Errorf("a program reads %s, through a link %s and as held %s; want one digest", held, linked, HeldReadDigest(program, held))
	}
	testcheck.NoError(t, os.Chtimes(copied, stamp.Add(time.Hour), stamp.Add(time.Hour)))
	if HeldReadDigest(program, held) == held {
		t.Errorf("%s reads as it did once its library %s was replaced", program, copied)
	}
	testcheck.NoError(t, os.Chtimes(copied, stamp, stamp))
	if HeldReadDigest(program, held) == held {
		t.Error("restoring the library timestamp restored credit")
	}
	for _, name := range []string{"script", "runtime/library"} {
		root := t.TempDir()
		testcheck.WriteTextFile(t, root, name, "#!/bin/sh\n")
		path := filepath.Join(root, strings.Split(name, "/")[0])
		was := testcheck.Must(RuntimeDigest(path))(t)
		testcheck.WriteTextFile(t, root, name, "#!/bin/sh\nexit 0\n")
		if HeldReadDigest(path, was) == was {
			t.Errorf("%s reads as it did once changed", path)
		}
		testcheck.NoError(t, os.RemoveAll(path))
		if _, err := RuntimeDigest(path); err == nil || HeldReadDigest(path, was) == was {
			t.Errorf("%s holds a pass though it is gone", path)
		}
	}
}
