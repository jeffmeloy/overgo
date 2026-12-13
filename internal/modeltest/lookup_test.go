package modeltest

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/testcheck"
	"overgo/internal/testlog"
)

// lookupChild says, to a process of this test binary, to run the lookups TestAModelIsFoundByNameWithoutAStore holds;
// conversions and qwen2Model are where the data root keeps the converter's output and the GGUF named for qwen2.
const (
	lookupChild = "OVERGO_MODELTEST_LOOKUP_CHILD"
	conversions = "overgo-hfconvert"
	qwen2Model  = "Qwen2.5-0.5B-f16.gguf"
)

// TestAModelIsFoundByNameWithoutAStore holds a test's lookup of a model to the name it gives, read-only, in a data root
// whose store holds nothing (store-pins/no-live-path): a directory under the models root, a file by its path under it,
// a conversion of that name, and the GGUF named for an architecture, held to its header. The lookups had read the live
// store's registrations. Only the named models are looked at, and nothing in the store, in the log go test keeps a pass
// by, so an edit to another model owes the test nothing (SQA-745). The lookups run in a process of this binary that
// keeps that log, on the data root it is started with.
func TestAModelIsFoundByNameWithoutAStore(t *testing.T) {
	t.Parallel()
	if os.Getenv(lookupChild) != "" {
		started := testcheck.Must(dataroot.Resolve())(t)
		for name, want := range map[string]string{
			"wanted":             filepath.Join(started.Models, "wanted"),
			"nested/wanted.gguf": filepath.Join(started.Models, "nested", "wanted.gguf"),
			"converted.gguf":     filepath.Join(started.Checkpoints, conversions, "converted.gguf"),
		} {
			if got := Directory(t, name); got != want {
				t.Errorf("the model named %s is found at %q, want %q", name, got, want)
			}
		}
		if got, want := GGUF(t, "qwen2"), filepath.Join(started.Checkpoints, conversions, qwen2Model); got != want {
			t.Errorf("the GGUF named for qwen2 is found at %q, want %q", got, want)
		}
		return
	}
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	header := func(architecture string) string {
		var written bytes.Buffer
		testcheck.NoError(t, gguf.Write(&written, []gguf.Metadata{{Key: architectureKey, Value: gguf.Value{Type: gguf.ValueTypeString, Data: architecture}}}, nil, gguf.WriteOptions{}))
		return written.String()
	}
	testcheck.NoError(t, os.MkdirAll(roots.Store, 0o700))
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "wanted"), "weights.bin", "weights")
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "other"), "weights.bin", "other weights")
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "nested"), "wanted.gguf", header("fixture"))
	testcheck.WriteTextFile(t, filepath.Join(roots.Models, "nested"), "other.gguf", header("qwen2"))
	testcheck.WriteTextFile(t, filepath.Join(roots.Checkpoints, conversions), "converted.gguf", header("fixture"))
	testcheck.WriteTextFile(t, filepath.Join(roots.Checkpoints, conversions), qwen2Model, header("qwen2"))
	testLog := filepath.Join(t.TempDir(), "test.log")
	child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestAModelIsFoundByNameWithoutAStore$", "-test.testlogfile="+testLog)
	child.Env = append(dataroot.EnvWith(os.Environ(), base), lookupChild+"=1")
	if output, err := child.CombinedOutput(); err != nil {
		t.Fatalf("the lookup failed: %v\n%s", err, output)
	}
	reads := testcheck.Must(testlog.Read(testLog, testcheck.Must(os.Getwd())(t)))(t)
	for _, paths := range []map[string]bool{reads.Opened, reads.Looked} {
		for path := range paths {
			for _, unnamed := range []string{filepath.Join(roots.Models, "other"), filepath.Join(roots.Models, "nested", "other.gguf"), roots.Store + string(filepath.Separator)} {
				if strings.HasPrefix(path, unnamed) {
					t.Errorf("the lookups of the named models read %s", path)
				}
			}
		}
	}
}
