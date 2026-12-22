//go:build modeltest

package main

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/testcheck"
)

type stillVerdict string

const (
	stillPass        stillVerdict = "pass"
	stillFail        stillVerdict = "fail"
	stillUnsupported stillVerdict = "unsupported"
)

// reportStillCheck keeps unsupported comparisons visible alongside real outcomes.
func reportStillCheck(t *testing.T, name string, verdict stillVerdict, detail string) {
	t.Helper()
	t.Logf("%-46s  %-11s  %s", name, verdict, detail)
	if verdict != stillPass && verdict != stillUnsupported {
		t.Fail()
	}
}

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
	checkStillFiles(t, base, "eager/SHA256SUMS", "ab35aa0dbbade84603b34c4b9924395cda3a608ebf5cfaea7b8a5f74c3e23666")

	t.Logf("%-46s  %-11s  %s", "Checkpoint", "sd-server", "f5917dd27b startup")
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
			reportStillCheck(t, probe.model, stillFail, "unconfirmed startup outcome")
			continue
		}
		reportStillCheck(t, probe.model, stillUnsupported, probe.reason)
	}
}

func checkStillFiles(t *testing.T, base, inventory, pin string) {
	t.Helper()
	sums := testcheck.Must(artifact.ReadContentFile(filepath.Join(base, inventory)))(t)
	if artifact.SHA256Hex(sums) != pin {
		t.Fatal("still comparison inventory changed")
	}
	for line := range strings.Lines(string(sums)) {
		digest, name, _ := strings.Cut(strings.TrimSpace(line), "  ")
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(base, name)))(t).DigestHex() != digest {
			t.Fatalf("changed comparison input %s", name)
		}
	}
}

// TestStillModelSetParity checks installed packed profiles and replays pinned
// draws. The plan checks the two oscillator paths and SimpleDiffusion in
// their own packages, separately from sd-server startup support.
func TestStillModelSetParity(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	packed := map[string]string{
		"klein":        roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"),
		"turbo":        roots.References("z-image-turbo", "f3474f68ad26d594"),
		"bookstudio-z": roots.References("bookstudio"),
		"krea-dev":     roots.References("bookstudio", "flux1-krea"),
		"kontext-dev":  roots.References("bookstudio", "flux1-kontext"),
	}
	if len(packed) != len(flowRecipes) {
		t.Fatal("packed recipe coverage changed")
	}
	for name, path := range packed {
		_, profile, err := latentimage.ResolvePackedFiles(path)
		testcheck.NoError(t, err)
		profile = testcheck.Must(profile.WithSageAttention())(t)
		pin := flowRecipes[name]
		if profile.ID.DigestHex() != pin.sage.profile {
			t.Fatalf("%s installed profile differs from the draw", name)
		}
	}

	for _, check := range []struct {
		name, scope string
		verify      func(*testing.T)
	}{
		{"Klein generation", "sd-server", TestKleinGenerationParity},
		{"Klein edits", "sd-server", TestKleinEditParity},
		{"Fantasi Z-Image Turbo", "sd-server", TestZImageTurboParity},
		{"FLUX.1 Krea and Kontext", "sd-server", TestFluxDevParity},
		{"Krea-2-Turbo", "sd-server", TestKreaTurboParity},
		{"MOSS-Image-SFT", "sd-server", TestMOSSImageParity},
		{"BookStudio mixed Z-Image", "native only", TestBookStudioTurboNative},
		{"SenseNova Infographic", "native only", TestSenseNovaInfographicNative},
		{"MiniMax H3 Image", "native only", TestH3StillNative},
	} {
		verdict := stillPass
		if !t.Run(check.name, check.verify) {
			verdict = stillFail
		}
		reportStillCheck(t, check.name, verdict, check.scope)
	}
}
