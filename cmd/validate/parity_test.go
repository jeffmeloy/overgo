package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/dataroot"
	"overgo/internal/gguftest"
	"overgo/internal/jsonfile"
	"overgo/internal/parity"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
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
	for name := range paritySubcommands(t.Context()) {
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
		return runParity(t.Context(), []string{"compare", "-model-sha256", pin, "-reference", ref, "-candidate", got, "-log", filepath.Join(dir, "compare.log")}, io.Discard)
	}
	testcheck.NoError(t, compare(model))
	if err := compare(artifact.SHA256Hex(nil)); err == nil || !strings.Contains(err.Error(), "model digest") {
		t.Fatalf("different model: %v", err)
	}
}

func TestReferenceCaptureWritesARecord(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	spec := filepath.Join(root, "spec.json")
	bin := filepath.Join(root, "llama-debug")
	model := gguftest.TempGGUF(t, "sample.gguf", gguftest.Entries("sample", "tokenizer.ggml.tokens", []string{"a", "b"}, ".embedding_length", 2), nil)
	out := filepath.Join(root, "saved")
	args := []string{"-spec", spec, "-model", model, "-binary", bin, "-out", out}
	if err := runParity(t.Context(), append([]string{"capture"}, args...), io.Discard); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("want missing specification, got %v", err)
	}
	if checkOffload("load_tensors: offloaded 3/3 layers to GPU\n") != nil || checkOffload("load_tensors: offloaded 0/0 layers to GPU") == nil || checkOffload("load_tensors: offloaded 2/3 layers to GPU") == nil {
		t.Fatal("wrong device admission")
	}
	testcheck.NoError(t, os.WriteFile(bin, []byte("debug"), 0600))
	pin := artifact.SHA256Hex(testcheck.Must(os.ReadFile(model))(t))
	specData := map[string]any{"model_sha256": pin, "build": map[string]string{"llama-debug": artifact.SHA256Hex([]byte("debug"))}, "date": "2026-10-15", "context": 8,
		"prompts": []any{map[string]any{"text": "hello", "template": "{{ strftime_now('%Y-%m-%d') }} {{ prompt }}"}, map[string]any{"text": "example", "embedding": true}}}
	testcheck.NoError(t, jsonfile.Write(spec, specData, 0600))
	calls := 0
	var fault string
	run := func(ctx context.Context, cmd processcontrol.Command, card bool) (processcontrol.Receipt, string, error) {
		calls++
		arg := func(key string) string {
			i := slices.Index(cmd.Args, key)
			if i < 0 {
				t.Fatalf("missing %s", key)
			}
			return cmd.Args[i+1]
		}
		if cmd.Path != bin || arg("--model") != model || card != (arg("--device") == "CUDA0") || card != (arg("--gpu-layers") == "all") {
			t.Fatalf("bad command %v", cmd)
		}
		name := filepath.Join(arg("--logits-output-dir"), "llamacpp-sample")
		embedding := slices.Contains(cmd.Args, "--embedding")
		if embedding {
			name += "-embeddings"
		} else if arg("--prompt") != "2026-10-15 hello" {
			t.Fatal("date not held", cmd.Args)
		}
		hardware := "card"
		value := float32(1)
		tokens := []byte{0, 0, 0, 0}
		if !card {
			hardware = "host"
			value = 1.25
			if fault == "token" {
				tokens[0] = 1
			}
			if fault == "nonfinite" {
				value = float32(math.Inf(1))
			}
		} else if embedding && calls == 6 {
			value = 2
		}
		raw := binaryschema.LittleEndian.Float32s([]float32{value, 0})
		if fault == "short" {
			raw = raw[:4]
		}
		testcheck.NoError(t, os.WriteFile(name+"-tokens.bin", tokens, 0600))
		testcheck.NoError(t, os.WriteFile(name+".bin", raw, 0600))
		return processcontrol.Receipt{WallNS: 42, PeakResidentBytes: 64}, hardware, nil
	}
	capture := func() error {
		return captureReference(t.Context(), flag.NewFlagSet("capture", flag.ContinueOnError), args, run)
	}
	testcheck.NoError(t, capture())
	var index struct {
		Spec     referenceSpec
		Readings []captureReading
	}
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(out, "index.json"), &index))
	if calls != 6 || len(index.Readings) != 2 || !index.Readings[0].Repeated || index.Readings[1].Repeated {
		t.Fatalf("repeat audit %d %+v", calls, index)
	}
	for i, reading := range index.Readings {
		ref := filepath.Join(out, reading.Card)
		var r parity.Record
		testcheck.NoError(t, jsonfile.DecodeStrict(ref, &r))
		if r.TemplateDate != "2026-10-15" || r.Wall != 42 || r.PeakBytes != 64 || r.ModelSHA256 != pin || len(r.Stages) != 1 || !slices.Equal(r.TokenIDs, []uint32{0}) {
			t.Fatalf("bad capture %+v", r)
		}
		stage := r.Stages[0]
		if stage.Name != []string{"logits", "embeddings"}[i] || stage.Bound.CardHost == nil || *stage.Bound.CardHost != 0.25 {
			t.Fatalf("stage %+v", stage)
		}
		compare := func(path string) error {
			return parity.NewCampaign(filepath.Join(root, "compare.log")).CompareRecords(pin, ref, filepath.Join(out, path))
		}
		testcheck.NoError(t, compare(reading.Host))
		if err := compare(reading.Repeat); (err == nil) != reading.Repeated {
			t.Fatalf("repeat check %v", err)
		}
	}
	if err := capture(); err == nil || calls != 6 {
		t.Fatal("overwrote capture")
	}
	for _, bad := range []string{"token", "short", "nonfinite", "digest"} {
		fault = bad
		path := filepath.Join(root, bad)
		args[len(args)-1] = path
		before := calls
		if bad == "digest" {
			testcheck.NoError(t, os.WriteFile(bin, []byte("changed"), 0600))
		}
		if err := capture(); err == nil || (bad == "digest" && calls != before) {
			t.Fatalf("%s accepted or ran wrong build: %v", bad, err)
		}
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatal("published failed capture", bad)
		}
	}
}
