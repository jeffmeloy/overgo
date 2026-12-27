package main

import (
	"bytes"
	"errors"
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/parity"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// formerParityCommands are the commands each parity replaced.
var formerParityCommands = map[string]string{
	"sensenova": "sensenovaparity", "vqa": "vqaparity",
}

// TestParitySubcommandsReplaceTheirCommands holds each parity, one subtest by
// its name, to the command it replaced: the command is gone and the parity
// is reached by name through validate -parity, its help listing its own
// flags on a set named for it, without running a comparison. An unknown or
// missing name is refused with the parities listed.
func TestParitySubcommandsReplaceTheirCommands(t *testing.T) {
	base := t.TempDir()
	testcheck.NoError(t, os.Mkdir(dataroot.ForBase(base).Store, 0o700))
	t.Setenv(dataroot.Env, base)
	for name := range paritySubcommands {
		t.Run(name, func(t *testing.T) {
			if former, known := formerParityCommands[name]; known {
				if _, err := os.Stat(filepath.Join("..", former)); !os.IsNotExist(err) {
					t.Errorf("cmd/%s still exists beside validate -parity %s (%v)", former, name, err)
				}
			}
			var usage bytes.Buffer
			if err := runArgs(t.Context(), []string{"-parity", name, "-h"}, nil, &usage); !errors.Is(err, flag.ErrHelp) ||
				!strings.Contains(usage.String(), "validate -parity "+name) || !strings.Contains(usage.String(), "-model") || strings.Contains(usage.String(), "-repo") {
				t.Errorf("validate -parity %s -h = %v with usage %q, want its own flags without -repo", name, err, usage.String())
			}
		})
	}
	for _, args := range [][]string{{"-parity"}, {"-parity", "absent"}} {
		if err := runArgs(t.Context(), args, nil, io.Discard); err == nil || !strings.Contains(err.Error(), "moss-transformer, sensenova, vqa") {
			t.Errorf("validate %v = %v, want the parities listed", args, err)
		}
	}
}

// TestParityInputsAreReads holds two paths validate asks the data root after to the read notes a covered test's credit
// is carried on: the image the vision-QA ladder runs on, each candidate asked after noted whether it is there or not
// and the one chosen with them, and the model file whose GGUF header names a prototype, noted where no file is there.
// What a pass holds each by moves once it is added, so a pass is not carried over its arrival (SQA-928).
func TestParityInputsAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	request := filepath.Join(base, "datasets", "vqa", "request.jpg")
	demo := vqaDemoImage(filepath.Join(base, "models"))
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(demo), 0o755))
	testcheck.NoError(t, os.WriteFile(demo, []byte("picture"), 0o644))
	if chosen := testcheck.Must(firstPresentImage(request, demo))(t); chosen != demo {
		t.Fatalf("the image chosen is %s, want the demo case's %s", chosen, demo)
	}
	model := filepath.Join(base, "models", "absent", "model.gguf")
	if prototype := testcheck.Must(ggufPrototype(model))(t); prototype != "" {
		t.Fatalf("an absent model file names the prototype %q", prototype)
	}
	noted := testcheck.Must(dataroot.ReadNotes(notes, base))(t)
	for _, probed := range []string{request, demo, model} {
		name := filepath.ToSlash(testcheck.Must(filepath.Rel(base, probed))(t))
		if !slices.Contains(noted, name) {
			t.Errorf("the asking after %s is not noted; the notes are %q", name, noted)
		}
	}
	for _, path := range []string{request, model} {
		held := plan.DataReadDigest(path)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
		testcheck.NoError(t, os.WriteFile(path, []byte("arrived"), 0o644))
		if plan.DataReadDigest(path) == held {
			t.Errorf("a pass that found no %s is still held as %q once it is there", path, held)
		}
	}
}

// TestParityCompareUsesRequestedModel binds replay to the caller's model,
// even when both saved indexes agree with each other.
func TestParityCompareUsesRequestedModel(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	model := artifact.SHA256Hex([]byte("checkpoint"))
	write := func(build string) string {
		raw := make([]byte, 4)
		name := build + ".f32"
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), raw, 0600))
		index := filepath.Join(dir, build+".json")
		testcheck.NoError(t, jsonfile.Write(index, parity.Record{
			ModelSHA256: model, Build: build, Precision: "f32", Hardware: "host", CapturedAt: time.Unix(1, 0), Wall: time.Second, PeakBytes: 4, TokenIDs: []uint32{1},
			Stages: []parity.RecordStage{{Name: "out", Asset: name, Bound: parity.Bound{Bits: true}, Tensor: parity.Tensor{Shape: []int{1}, Sha256: artifact.SHA256Hex(raw)}}},
		}, 0600))
		return index
	}
	ref, got := write("ref"), write("got")
	compare := func(pin string) error {
		return runParity([]string{"compare", "-model-sha256", pin, "-reference", ref, "-candidate", got, "-log", filepath.Join(dir, "compare.log")}, io.Discard)
	}
	testcheck.NoError(t, compare(model))
	if err := compare(artifact.SHA256Hex(nil)); err == nil || !strings.Contains(err.Error(), "model digest") {
		t.Fatalf("different model: %v", err)
	}
}
