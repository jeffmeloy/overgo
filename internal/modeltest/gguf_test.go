package modeltest

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// TestAGGUFDeclaresItsArchitecture holds the header read GGUF holds a named file to: the architecture is read from the
// header's first entry, or through the canonical reader when another entry comes first; a file that cannot be read is
// an error, never an architecture it lacks, and is read again once it is repaired. Tiny fixtures stand in for models,
// so no model or device is needed.
func TestAGGUFDeclaresItsArchitecture(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	encode := func(metadata ...gguf.Metadata) []byte {
		t.Helper()
		var encoded bytes.Buffer
		testcheck.NoError(t, gguf.Write(&encoded, metadata, nil, gguf.WriteOptions{}))
		return encoded.Bytes()
	}
	text := func(key, value string) gguf.Metadata {
		return gguf.Metadata{Key: key, Value: gguf.Value{Type: gguf.ValueTypeString, Data: value}}
	}
	write := func(name string, data []byte) string {
		t.Helper()
		path := filepath.Join(directory, name)
		testcheck.NoError(t, os.WriteFile(path, data, 0o600))
		return path
	}
	valid := encode(text(architectureKey, "fixture"))
	for path, want := range map[string]string{
		write("first.gguf", valid): "fixture",
		write("late.gguf", encode(text("general.name", "an architecture after another entry"), text(architectureKey, "late"))): "late",
		write("none.gguf", encode(text("general.name", "no architecture"))):                                                    "",
	} {
		if got, err := declaredArchitecture(path); err != nil || got != want {
			t.Errorf("%s declares %q, %v; want %q", filepath.Base(path), got, err, want)
		}
	}
	broken := write("broken.gguf", valid[:len(gguf.Magic)+1])
	if got, err := declaredArchitecture(broken); err == nil {
		t.Fatalf("an unreadable GGUF declared %q instead of failing", got)
	}
	write("broken.gguf", valid)
	if got, err := declaredArchitecture(broken); err != nil || got != "fixture" {
		t.Fatalf("the repaired GGUF declares %q, %v; a failed read was remembered", got, err)
	}
}
