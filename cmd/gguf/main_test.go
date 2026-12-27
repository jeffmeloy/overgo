package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/controlvector"
	"overgo/internal/testcheck"
)

// formerCommands are the model-file commands each subcommand replaced.
var formerCommands = map[string]string{
	"audio": "audio-inspect", "convert": "hf-gguf-convert", "convert-gemma4": "gemma4-gguf-convert", "hash": "gguf-hash",
	"inspect": "inspect-gguf", "merge": "gguf-merge", "quantize": "gguf-quantize",
	"safetensors": "inspect-safetensors", "split": "gguf-split",
}

// newSubcommands are the model-file tools that replaced no command: each was
// built as a subcommand, so there is no former command to be gone.
var newSubcommands = map[string]bool{"control-vector": true, "convert-lora": true, "merge-lora": true, "pinned": true}

// TestGGUFSubcommandsReplaceTheirCommands holds each subcommand, one subtest
// by its name, to the command it replaced: the command is gone and the tool
// is reached by name through gguf, refusing missing arguments with its own
// usage. A subcommand that replaced none says so in newSubcommands. An unknown
// name is refused with every subcommand listed.
func TestGGUFSubcommandsReplaceTheirCommands(t *testing.T) {
	t.Parallel()
	for name := range subcommands {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			former, known := formerCommands[name]
			switch {
			case newSubcommands[name]:
				if known {
					t.Fatalf("gguf %s is listed as both new and a replacement of cmd/%s", name, former)
				}
			case !known:
				t.Fatalf("gguf %s names no command it replaced", name)
			default:
				if _, err := os.Stat(filepath.Join("..", former)); !os.IsNotExist(err) {
					t.Errorf("cmd/%s still exists beside gguf %s (%v)", former, name, err)
				}
			}
			if err := runSubcommand([]string{name}); err == nil || !strings.Contains(err.Error(), "gguf "+name) {
				t.Errorf("gguf %s with no arguments = %v, want its usage", name, err)
			}
		})
	}
	t.Run("unknown", func(t *testing.T) {
		t.Parallel()
		err := runSubcommand([]string{"absent"})
		if err == nil {
			t.Fatal("an unknown subcommand ran")
		}
		for name := range subcommands {
			if !strings.Contains(err.Error(), name) {
				t.Errorf("unknown subcommand = %v, want %s listed", err, name)
			}
		}
	})
}

func TestControlVectorCommand(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	write := func(name string, layer int, row []float32) string {
		file := filepath.Join(dir, name+".gguf")
		m := controlvector.Map{Model: "fixture", Mode: "add", Width: 3, Layers: 4, Directions: map[int][]float32{layer: row}}
		testcheck.NoError(t, m.Save(file))
		return file
	}
	input := write("input", 2, []float32{2, -3, 0})
	keep := write("keep", 2, []float32{1, 0, 0})
	other := write("other", 1, []float32{1, 0, 0})
	run := func(extra ...string) error {
		return runSubcommand(append([]string{"control-vector", "-model", "fixture", "-width", "3", "-layers", "4", "-input", input}, extra...))
	}
	testcheck.NoError(t, run())
	out := filepath.Join(dir, "out.gguf")
	for _, args := range [][]string{{"-output", input}, {"-protect", keep}, {"-protect", other, "-output", out}, {"-protect", input, "-output", out}} {
		if err := run(args...); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	testcheck.NoError(t, run("-protect", keep, "-output", out))
	copyPath := filepath.Join(dir, "copy.gguf")
	testcheck.NoError(t, run("-output", copyPath))
	for path, want := range map[string][]float32{input: {2, -3, 0}, copyPath: {2, -3, 0}, out: {0, -1, 0}} {
		m := testcheck.Must(controlvector.Load(path, "fixture", 4, 3))(t)
		if m.Mode != "add" || len(m.Directions) != 1 || !slices.Equal(m.Directions[2], want) {
			t.Fatalf("%s: got %+v, want %v", path, m, want)
		}
	}
}
