package gguf

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestADirectoryOpensOnlyThroughTheOpenerItsCallerGives holds a model directory to opening through the opener its
// caller gives and through nothing else: no import or link order decides it. A stand-in opener serves the directory
// as the GGUF file it holds, and its refusal names the directory; a file opens as Open opens it, the opener untouched;
// and with no opener a directory is refused by name (ErrDirectory), saying which path it was given.
func TestADirectoryOpensOnlyThroughTheOpenerItsCallerGives(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	held := filepath.Join(directory, "model.gguf")
	testcheck.NoError(t, os.WriteFile(held, buildFixture(t), 0o600))
	var asked []string
	standIn := func(path string) (*File, error) {
		asked = append(asked, path)
		return Open(filepath.Join(path, "model.gguf"))
	}

	viewed := testcheck.Must(OpenThrough(directory, standIn))(t)
	testcheck.NoError(t, viewed.Close())
	if len(asked) != 1 || asked[0] != directory {
		t.Fatalf("the opener was asked for %q, want the directory %q once", asked, directory)
	}
	file := testcheck.Must(OpenThrough(held, standIn))(t)
	testcheck.NoError(t, file.Close())
	if len(asked) != 1 {
		t.Fatalf("a file was opened through the directory opener: %q", asked)
	}

	refusal := errors.New("not a folder the stand-in knows")
	if _, err := OpenThrough(directory, func(string) (*File, error) { return nil, refusal }); !errors.Is(err, refusal) || !strings.Contains(err.Error(), directory) {
		t.Fatalf("an opener's refusal = %v; want it, naming %s", err, directory)
	}
	for name, open := range map[string]func(string) (*File, error){
		"Open":                 Open,
		"OpenThrough(nothing)": func(path string) (*File, error) { return OpenThrough(path, nil) },
	} {
		refused, err := open(directory)
		if !errors.Is(err, ErrDirectory) || !strings.Contains(err.Error(), directory) {
			t.Fatalf("%s(directory) = %v, %v; want ErrDirectory naming %s", name, refused, err, directory)
		}
	}
}
