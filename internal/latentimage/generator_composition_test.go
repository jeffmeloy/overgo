package latentimage

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func compactGeneratorFixture(t *testing.T) (string, *safetensors.Source) {
	t.Helper()
	root := testutil.ExtractTarGzip(t, filepath.Join("..", "..", "fixtures", "moss", "generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
	id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, "reference.safetensors"))
	if err != nil || id.DigestHex() != "084332711dc6be4bae81d54cec4fd5319beb5d209d61855706c16874e9d50d86" {
		t.Fatal("reference identity", err)
	}
	s := testcheck.Must(safetensors.OpenFile(filepath.Join(root, "reference.safetensors")))(t)
	t.Cleanup(func() { s.Close() })
	for _, metadata := range s.Metadata {
		var files map[string]string
		if err = json.Unmarshal([]byte(metadata["files"]), &files); err != nil {
			t.Fatal(err)
		}
		for name, want := range files {
			if !filepath.IsLocal(name) {
				t.Fatal(name)
			}
			id, e := artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, name))
			if e != nil || id.DigestHex() != want {
				t.Fatal("component identity", name, e)
			}
		}
	}
	return root, s
}

func TestMOSSProfileBindsSourcePolicy(t *testing.T) {
	root, source := compactGeneratorFixture(t)
	profile, err := ResolveProfile(root)
	testcheck.NoError(t, err)
	if profile.Prompt.MaxTokens != 4096 || !profile.Prompt.EnableThinking || profile.Rotary == nil || profile.Rotary.Guidance != 3 || profile.Rotary.SpatialScale != 16 || profile.Sampling.DefaultSteps != 50 {
		t.Fatal("source policy differs")
	}
	t.Run("reset", func(t *testing.T) {
		request := Request{Prompt: "blue cube", NegativePrompt: "red", Height: 32, Width: 48, Steps: 3, Seed: 42}
		// Reset configures the schedule on the host. No device is opened.
		g := &Generator{modelDir: root, profile: profile, request: request, completed: true,
			rotary: &rotaryGeneration{runtime: new(graphruntime.ResidentSession), transformer: testcheck.Must(ReadRotaryTransformer(root))(t)}}
		draws := mossDraws{root: root, profile: profile, generator: g}
		other := draws
		other.root = "another checkpoint"
		if other.compatible(request) {
			t.Fatal("reused another checkpoint")
		}
		other = draws
		other.profile.ID = artifact.ID{}
		if other.compatible(request) {
			t.Fatal("reused another profile")
		}
		for _, change := range []func(*Request){
			func(r *Request) { r.Width++ }, func(r *Request) { r.Height++ },
			func(r *Request) { r.Seed++ }, func(r *Request) { r.EightBitAttention = true },
		} {
			other := request
			change(&other)
			if draws.compatible(other) {
				t.Fatalf("reused a draw for %+v", other)
			}
		}
		g.request.Prompt = "previous prompt"
		g.schedule = testcheck.Must(profile.rotarySchedule(t.Context(), request))(t)
		g.schedule.Sigmas[0] = 0
		check := mossGenerationCheck{name: "rectangle", prefix: "rectangle.", source: source,
			id:         testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(root, "reference.safetensors")))(t),
			tolerances: map[string]mossStageTolerance{"F32": {}}, report: json.NewEncoder(io.Discard), first: make(map[string]mossComparison)}
		compare := func() error {
			values := make([]float32, len(g.schedule.Sigmas))
			for i, sigma := range g.schedule.Sigmas {
				values[i] = float32(sigma)
			}
			return check.observe("schedule.sigmas", values)
		}
		if err := compare(); err == nil || !strings.Contains(err.Error(), "violates frozen comparison in rectangle/schedule.sigmas") {
			t.Fatalf("corrupt sigmas did not fail their comparison: %v", err)
		}
		if !draws.compatible(request) || testcheck.Must(draws.next(t.Context(), request))(t) != g || g.request.Prompt != request.Prompt {
			t.Fatal("reset lost the warm session or the next prompt")
		}
		testcheck.NoError(t, compare())
		if _, err := draws.next(t.Context(), request); err == nil {
			t.Fatal("reused an unfinished draw")
		}
	})
	path := filepath.Join(root, "tokenizer", "chat_template.jinja")
	if err = os.WriteFile(path, []byte("b{{ messages[0]['content'] }}"), 0600); err != nil {
		t.Fatal(err)
	}
	changed := testcheck.Must(ResolveProfile(root))(t)
	if profile.ID == changed.ID {
		t.Fatal("template change absent from profile identity")
	}
	path = filepath.Join(root, "scheduler", "scheduler_config.json")
	data := testcheck.Must(os.ReadFile(path))(t)
	var config map[string]any
	if err = json.Unmarshal(data, &config); err != nil {
		t.Fatal(err)
	}
	config["invert_sigmas"] = true
	data = testcheck.Must(json.Marshal(config))(t)
	if err = os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err = ResolveProfile(root); err == nil {
		t.Fatal("unsupported scheduler policy accepted")
	}
}
