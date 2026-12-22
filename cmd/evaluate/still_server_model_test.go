//go:build modeltest

package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestStillServerSupport identifies the six missing counterparts on the
// separate f5917dd build. A failed preload establishes no render, timing
// or quality result. The installed client reference remains 532d2c15c4.
func TestStillServerSupport(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-server", "newer-f5917dd")
	read := func(name string) []byte {
		return testcheck.Must(artifact.ReadContentFile(filepath.Join(base, name)))(t)
	}
	// Pin the unmodified executable, source and submodule revisions, component
	// identities, headers, exact arguments, exit codes and original diagnostics.
	sums := read("eager/SHA256SUMS")
	if artifact.SHA256Hex(sums) != "ab35aa0dbbade84603b34c4b9924395cda3a608ebf5cfaea7b8a5f74c3e23666" {
		t.Fatal("sd-server eager load inventory changed")
	}
	for line := range strings.Lines(string(sums)) {
		digest, name, _ := strings.Cut(strings.TrimSpace(line), "  ")
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(base, name)))(t).DigestHex() != digest {
			t.Fatalf("changed sd-server comparison input %s", name)
		}
	}

	for _, probe := range []struct{ name, model, reason string }{
		{"mixed", "qwen_3_4b_fp8_mixed.safetensors", "[160, 1024, 1, 1], expected a scalar or 1024 output scales"},
		{"h3", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "[1600, 5120, 1, 1], expected a scalar or 5120 output scales"},
		{"sense", "SenseNova-U1-8B-MoT-Infographic-V3", "'fm_modules.fm_head.conv1.weight' not in model metadata"},
		{"simple", "step_799.safetensors", "cannot identify model family"},
		{"un0", "Un-0/model.safetensors", "cannot identify model family"},
		{"cifar", "cifar10_n1024.pt", "duplicate tensor in model source: step"},
	} {
		dir := "eager/" + probe.name + "/"
		argv, log := string(read(dir+"argv")), string(read(dir+"server.log"))
		if !strings.Contains(argv, "--eager-load\n") || !strings.Contains(argv, probe.model+"\n") ||
			!strings.Contains(log, "commit f5917dd27b") || !strings.Contains(log, "Startup model loading failed:") ||
			!strings.Contains(log, probe.reason) || string(read(dir+"exit-code")) != "1\n" {
			t.Fatalf("unconfirmed startup outcome for %s", probe.model)
		}
		t.Logf("%s unavailable on f5917dd, %s", probe.model, probe.reason)
	}
}
