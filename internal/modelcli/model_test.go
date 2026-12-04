package modelcli

import (
	"flag"
	"os"
	"path/filepath"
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
