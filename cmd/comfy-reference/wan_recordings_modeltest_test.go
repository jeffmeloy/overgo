//go:build modeltest

package main

import (
	"cmp"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// wanRecordingFiles names every tracked Wan 2.1 ComfyUI recording receipt in
// fixtures/comfy/wan-official/recordings so every fixture file has an explicit
// whole-path reader.
var wanRecordingFiles = []string{
	"fixtures/comfy/wan-official/recordings/pass-1/camera-pan-right.json",
	"fixtures/comfy/wan-official/recordings/pass-1/camera-zoom-in.json",
	"fixtures/comfy/wan-official/recordings/pass-1/control-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/pass-1/control-published.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-only-cfg-zero-star.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-only-slg.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-only-temp-attn.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-published.json",
	"fixtures/comfy/wan-official/recordings/pass-1/inp-start-only.json",
	"fixtures/comfy/wan-official/recordings/pass-1/t2v-33f.json",
	"fixtures/comfy/wan-official/recordings/pass-1/t2v-81f.json",
	"fixtures/comfy/wan-official/recordings/pass-2/camera-pan-right.json",
	"fixtures/comfy/wan-official/recordings/pass-2/camera-zoom-in.json",
	"fixtures/comfy/wan-official/recordings/pass-2/control-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/pass-2/control-published.json",
	"fixtures/comfy/wan-official/recordings/pass-2/inp-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/pass-2/inp-published.json",
	"fixtures/comfy/wan-official/recordings/pass-2/inp-start-only.json",
	"fixtures/comfy/wan-official/recordings/pass-2/t2v-33f.json",
	"fixtures/comfy/wan-official/recordings/pass-2/t2v-81f.json",
	"fixtures/comfy/wan-official/recordings/seed-2/camera-pan-right.json",
	"fixtures/comfy/wan-official/recordings/seed-2/camera-zoom-in.json",
	"fixtures/comfy/wan-official/recordings/seed-2/control-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/seed-2/control-published.json",
	"fixtures/comfy/wan-official/recordings/seed-2/inp-guidance-off.json",
	"fixtures/comfy/wan-official/recordings/seed-2/inp-published.json",
	"fixtures/comfy/wan-official/recordings/seed-2/inp-start-only.json",
	"fixtures/comfy/wan-official/recordings/seed-2/t2v-33f.json",
	"fixtures/comfy/wan-official/recordings/seed-2/t2v-81f.json",
}

// TestTheWanRecordingsAgreeAndParseStrictly holds all four official Wan 2.1
// ComfyUI recordings (T2V, Fun InP, Fun Control, Fun Camera) to strict schema
// parsing, model SHA-256 pinning, sigmas/progress/per-node timing integrity,
// precision declaration, disk blob SHA-256 integrity, pass-1/pass-2 agreement
// on one seed, and distinct latents/outputs across two seeds.
func TestTheWanRecordingsAgreeAndParseStrictly(t *testing.T) {
	root := testutil.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve(root))(t)
	references := filepath.Join(roots.References(), "comfy", "wan-official")
	recipe := testcheck.Must(modelartifact.ReadLocalImport(filepath.Join(root, "internal", "modelrecipe", "wan_official_import.json")))(t)
	pins := map[string]string{}
	for _, file := range recipe.Files {
		pins[filepath.Base(file.Path)] = file.SHA256
	}
	templateHashes := map[string]string{}
	for _, name := range []string{
		"text_to_video_wan.json",
		"wan2.1_fun_inp.json",
		"wan2.1_fun_control.json",
		"video_wan2.1_fun_camera_v1.1_1.3B.json",
	} {
		data := testcheck.Must(os.ReadFile(filepath.Join(root, wanOfficialFixture, name)))(t)
		templateHashes[name] = hashOf(data)
	}

	var readFiles []string
	read := func(run, variant string, spec wanVariantSpec) recording {
		t.Helper()
		rel := filepath.ToSlash(filepath.Join(wanOfficialFixture, "recordings", run, variant+".json"))
		readFiles = append(readFiles, rel)
		data := testcheck.Must(os.ReadFile(filepath.Join(root, rel)))(t)
		var taken recording
		testcheck.NoError(t, strictjson.DecodeBytes(data, &taken))
		if taken.Section != variant || taken.WorkflowFile != spec.WorkflowFile || taken.Workflow != templateHashes[spec.WorkflowFile] ||
			taken.Prompt == "" || taken.Milliseconds <= 0 || taken.PeakCardBytes == 0 || taken.Resumed {
			t.Fatalf("%s/%s: header mismatch (section=%q file=%q wf=%s prompt=%q ms=%d peak=%d resumed=%t)",
				run, variant, taken.Section, taken.WorkflowFile, taken.Workflow, taken.Prompt, taken.Milliseconds, taken.PeakCardBytes, taken.Resumed)
		}
		if taken.Precision == nil || taken.Precision.ComfyUIDiT == "" || taken.Precision.ComfyUITextEncoder == "" || taken.Precision.OvergoProfile == "" {
			t.Errorf("%s/%s: missing precision declaration: %+v", run, variant, taken.Precision)
		}
		if len(taken.NodeSeconds) == 0 {
			t.Errorf("%s/%s: missing per-node seconds", run, variant)
		}
		folders := map[string]bool{}
		for _, model := range taken.Models {
			folders[model.Folder] = true
			if model.SHA256 != pins[model.Name] {
				t.Errorf("%s/%s: model %+v does not match pinned sha256 %s", run, variant, model, pins[model.Name])
			}
		}
		if !folders["diffusion_models"] || !folders["text_encoders"] || !folders["vae"] {
			t.Errorf("%s/%s: models %+v missing diffusion_models/text_encoders/vae", run, variant, taken.Models)
		}
		if spec.WorkflowKind != "t2v" && !folders["clip_vision"] {
			t.Errorf("%s/%s: fun workflow missing clip_vision model", run, variant)
		}
		sigmas := taken.Sigmas["3"]
		if len(sigmas) < 2 || sigmas[len(sigmas)-1] != 0 || !slices.IsSortedFunc(sigmas, func(a, b float64) int { return cmp.Compare(b, a) }) {
			t.Errorf("%s/%s: invalid sampler 3 sigmas: %v", run, variant, sigmas)
		}
		if len(taken.Clips) == 0 {
			t.Errorf("%s/%s: missing decoded clip output", run, variant)
		}
		if recordedLatentSHA256(taken) == "" {
			t.Errorf("%s/%s: missing saved sampler latent", run, variant)
		}
		// Verify every saved output file and every decoded clip frame on disk.
		folder := filepath.Join(references, run, variant)
		savedNodes := map[string]bool{}
		for _, f := range taken.Files {
			savedNodes[f.Node] = true
			raw, err := os.ReadFile(filepath.Join(folder, f.Name))
			if err != nil || hashOf(raw) != f.SHA256 || len(raw) != f.Bytes {
				t.Errorf("%s/%s: file %s mismatch (want %s/%d, got len=%d err=%v)", run, variant, f.Name, f.SHA256, f.Bytes, len(raw), err)
			}
		}
		for _, required := range []string{"overgo-save-pos", "overgo-save-neg", "overgo-save-init"} {
			if !savedNodes[required] {
				t.Errorf("%s/%s: missing intermediate tensor save %s", run, variant, required)
			}
		}
		if spec.WorkflowKind != "t2v" {
			for _, required := range []string{"overgo-save-clipv", "overgo-save-cond-pos", "overgo-save-cond-neg"} {
				if !savedNodes[required] {
					t.Errorf("%s/%s: missing Fun conditioning intermediate %s", run, variant, required)
				}
			}
		}
		if spec.WorkflowKind == "camera" && !savedNodes["overgo-save-camera"] {
			t.Errorf("%s/%s: missing camera embedding intermediate", run, variant)
		}
		if spec.WorkflowKind == "control" && !savedNodes["overgo-save-canny"] {
			t.Errorf("%s/%s: missing Canny control frames", run, variant)
		}
		for _, clip := range taken.Clips {
			if clip.FPS <= 0 || clip.Width <= 0 || clip.Height <= 0 || len(clip.Frames) == 0 {
				t.Errorf("%s/%s: invalid clip metadata %+v", run, variant, clip)
			}
			for _, frame := range clip.Frames {
				raw, err := os.ReadFile(filepath.Join(folder, frame.Name))
				if err != nil || hashOf(raw) != frame.SHA256 || len(raw) != frame.Bytes {
					t.Errorf("%s/%s: clip frame %s mismatch (err=%v)", run, variant, frame.Name, err)
				}
			}
		}
		return taken
	}

	outputsByNode := func(taken recording) map[string][]string {
		byNode := map[string][]string{}
		for _, f := range taken.Files {
			// SaveVideo MP4 containers are reported under kind "images" and embed
			// per-run container/prompt metadata; their decoded frames are checked
			// bit-for-bit via taken.Clips below.
			if f.Type == "output" && !strings.HasSuffix(strings.ToLower(f.Name), ".mp4") {
				byNode[f.Node+" "+f.Kind] = append(byNode[f.Node+" "+f.Kind], f.SHA256)
			}
		}
		return byNode
	}

	clipShapes := func(clips []recordedClip) [][4]int {
		out := make([][4]int, len(clips))
		for i, clip := range clips {
			out[i] = [4]int{clip.Width, clip.Height, int(clip.FPS), len(clip.Frames)}
		}
		return out
	}

	for _, spec := range wanVariants() {
		p1 := read("pass-1", spec.Name, spec)
		if !spec.RecordWarm {
			continue
		}
		p2 := read("pass-2", spec.Name, spec)
		s2 := read("seed-2", spec.Name, spec)

		if p1.Prompt == p2.Prompt {
			t.Errorf("%s: pass-1 and pass-2 share prompt_id %s", spec.Name, p1.Prompt)
		}
		if p1.Request != p2.Request {
			t.Errorf("%s: pass-1 request %s != pass-2 request %s", spec.Name, p1.Request, p2.Request)
		}
		if !maps.EqualFunc(p1.Sigmas, p2.Sigmas, slices.Equal) {
			t.Errorf("%s: pass-1 and pass-2 sigmas differ", spec.Name)
		}
		if slices.Contains(p2.Cached, "3") {
			t.Errorf("%s: pass-2 returned KSampler node 3 from cache instead of running warm", spec.Name)
		}
		wantOut, gotOut := outputsByNode(p1), outputsByNode(p2)
		for key, hashes := range wantOut {
			if strings.HasSuffix(key, " images") || strings.HasSuffix(key, " latents") || strings.HasSuffix(key, " tensors") {
				if !slices.Equal(gotOut[key], hashes) {
					t.Errorf("%s: pass-2 output %s differed from pass-1", spec.Name, key)
				}
			}
		}
		if !slices.Equal(clipShapes(p1.Clips), clipShapes(p2.Clips)) {
			t.Errorf("%s: pass-2 clip geometry %v differed from pass-1 %v", spec.Name, clipShapes(p2.Clips), clipShapes(p1.Clips))
		}
		if recordedLatentSHA256(p1) == recordedLatentSHA256(s2) {
			t.Errorf("%s: seed-1 and seed-2 produced identical sampler latent %s", spec.Name, recordedLatentSHA256(p1))
		}
	}

	slices.Sort(readFiles)
	if !slices.Equal(readFiles, wanRecordingFiles) {
		t.Errorf("read Wan recordings %v; want %v", readFiles, wanRecordingFiles)
	}
}

func recordedLatentSHA256(taken recording) string {
	for _, f := range taken.Files {
		if f.Node == latentSaver("3") && f.Kind == "latents" {
			return f.SHA256
		}
	}
	return ""
}
