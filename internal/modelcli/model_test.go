package modelcli

import (
	"flag"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

func TestModelFlagsOpenOptions(t *testing.T) {
	flags := flag.NewFlagSet("test", flag.ContinueOnError)
	modelFlags := AddModelFlags(flags, "adapter")
	testcheck.NoError(t, flags.Parse([]string{"-device", "2", "-lora", "a.gguf", "-lora", "b.gguf"}))
	options := modelFlags.OpenOptions(0.5)
	if options.DeviceOrdinal != 2 {
		t.Fatalf("unexpected options: %+v", options)
	}
	if len(options.LoRAAdapters) != 2 || options.LoRAAdapters[0].Scale != 0.5 || options.LoRAAdapters[1].Path != "b.gguf" {
		t.Fatalf("unexpected adapters: %+v", options.LoRAAdapters)
	}
}

func TestModelFlagsRepositoryAndAdapters(t *testing.T) {
	base := t.TempDir()
	t.Setenv(dataroot.Env, base)
	flags := flag.NewFlagSet("test", flag.ContinueOnError)
	modelFlags := AddModelFlags(flags, "adapter")
	// Preserve the reviewed CLI default: CUDA ordinals start at zero.
	if *modelFlags.DeviceOrdinal != 0 {
		t.Fatalf("default device ordinal = %d, want 0", *modelFlags.DeviceOrdinal)
	}
	if _, err := modelFlags.RepositoryPath(); err == nil {
		t.Fatal("missing store under OVERGO_DATA_ROOT accepted")
	}
	storeDir := filepath.Join(base, "overgodb-store")
	testcheck.NoError(t, os.MkdirAll(storeDir, 0o700))
	testcheck.NoError(t, flags.Parse([]string{"-lora", "adapter.gguf"}))
	if repository, err := modelFlags.RepositoryPath(); err != nil || repository != storeDir {
		t.Fatalf("resolved repository = %q, %v; want %q", repository, err, storeDir)
	}
	paths := modelFlags.LoRAPaths()
	paths[0] = "changed.gguf"
	if got := modelFlags.LoRAPaths(); len(got) != 1 || got[0] != "adapter.gguf" {
		t.Fatalf("adapter paths alias flag storage: %v", got)
	}
	var absent *ModelFlags
	if _, err := absent.RepositoryPath(); err == nil {
		t.Fatal("absent flags accepted")
	}
	if _, err := OpenRunner(t.Context(), "", "missing.gguf", BuildOpenOptions(0, nil, 1)); err == nil {
		t.Fatal("model opening accepted an empty repository")
	}
}

func TestModelFlagsRejectEmptyLoRA(t *testing.T) {
	flags := flag.NewFlagSet("test", flag.ContinueOnError)
	AddModelFlags(flags, "adapter")
	if err := flags.Parse([]string{"-lora", "  "}); err == nil {
		t.Fatal("expected empty LoRA path rejection")
	}
}

// TestResolverProbesAreReads holds the asking after a served model's expert profile, beside the model, to the read
// notes a covered run's credit is carried on (SQA-929): a load that found no profile notes where it asked, so a
// profile installed there later moves what the run is held by, and the next load takes it.
func TestResolverProbesAreReads(t *testing.T) {
	// Serial: the notes a process keeps are named by a setting of the process.
	base := t.TempDir()
	notes := filepath.Join(t.TempDir(), "reads")
	testcheck.NoError(t, dataroot.StartReadNotes(notes, base))
	t.Setenv(dataroot.ReadsEnvironment, notes)
	model := filepath.Join(base, "models", "served", "model.gguf")
	if profile := testcheck.Must(heldExpertProfile(model))(t); profile != "" {
		t.Fatalf("a model with no profile beside it is given %q", profile)
	}
	if noted, want := testcheck.Must(dataroot.ReadNotes(notes, base))(t), "models/served/model.gguf.experts.strp"; !slices.Contains(noted, want) {
		t.Errorf("the asking after the absent %s is not noted; the notes are %q", want, noted)
	}
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(model), 0o755))
	testcheck.NoError(t, os.WriteFile(ExpertProfilePath(model), []byte("profile"), 0o644))
	if profile := testcheck.Must(heldExpertProfile(model))(t); profile != ExpertProfilePath(model) {
		t.Errorf("a model with a profile beside it is given %q", profile)
	}
}
