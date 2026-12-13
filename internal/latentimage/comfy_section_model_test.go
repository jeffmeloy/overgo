//go:build modeltest

package latentimage

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// comfySection is a recorded run of a MOSS Ultra section in ComfyUI (comfy-recorder): the inputs set over its request,
// the sigmas each sampler ran, its nodes' texts, its saved files, and its request's nodes' inputs; and the run's time.
type comfySection struct {
	Set          map[string]any       `json:"set"`
	Sigmas       map[string][]float64 `json:"sigmas"`
	Texts        map[string][]string  `json:"texts"`
	Milliseconds int64                `json:"milliseconds"`
	Files        []struct {
		Node   string `json:"node"`
		Name   string `json:"name"`
		SHA256 string `json:"sha256"`
	} `json:"files"`
	request map[string]struct {
		Inputs map[string]any `json:"inputs"`
	}
	// folder is where the run's files lie beside the store, under references/comfy/moss-ultra.
	folder string
}

// ultraPicture is the SHA-256 of the picture the recorder gave the image sections, kept beside the store.
const ultraPicture = "8f6948d0518656d9d19c2dc797e05e95fd990e37d84eadf0436d52be9de53d8a"

// readComfySectionFile reads the recording at its whole path under
// fixtures/comfy/moss-ultra/recordings/<run>/<slug>.json and its section's
// request.
func readComfySectionFile(t *testing.T, recording string) comfySection {
	t.Helper()
	rest, ok := strings.CutPrefix(recording, "fixtures/comfy/moss-ultra/recordings/")
	if !ok {
		t.Fatalf("comfy section path %q must start with fixtures/comfy/moss-ultra/recordings/", recording)
	}
	run, file, ok := strings.Cut(rest, "/")
	slug, hasJSON := strings.CutSuffix(file, ".json")
	if !ok || !hasJSON {
		t.Fatalf("comfy section path %q must name <run>/<slug>.json", recording)
	}
	return readComfySection(t, run, slug)
}

// resident is the generator that takes request: held where its resident session takes it, else one loaded for it in
// held's place, as a session director retires a session a request needs another for; a refusal other than for another
// session (anotherSession) fails tb. ctx closes held, and staged resets and loads.
func resident(tb testing.TB, ctx, staged context.Context, held *Generator, root string, profile Profile, request Request) *Generator {
	tb.Helper()
	if held != nil {
		err := held.Reset(staged, request)
		if err == nil {
			return held
		}
		if !anotherSession(err) {
			tb.Fatalf("the resident session refused a request it should take: %v", err)
		}
		closeReporting(tb, ctx, held)
	}
	return testcheck.Must(LoadGenerator(staged, root, profile, request))(tb)
}

// anotherSession says err is a resident session's refusal of a request another session must take, one of another
// extent or geometry (Generator.Reset, capabilityruntime.ErrResidentRefuses).
func anotherSession(err error) bool {
	return errors.Is(err, capabilityruntime.ErrResidentRefuses)
}

// readComfySection reads the recording of section (its slug) from run, and its section's request.
func readComfySection(t testing.TB, run, slug string) comfySection {
	t.Helper()
	repo := testcheck.RepoRoot(t)
	var section comfySection
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, "fixtures", "comfy", "moss-ultra", "recordings", run, slug+".json")))(t), &section))
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(repo, "fixtures", "comfy", "moss-ultra", "requests", slug+".json")))(t), &section.request))
	// The inputs the recorder set over the request are the ones ComfyUI ran (SQA-457): a case reading the request's own
	// had read the template's seed and an empty builder where the recording set others.
	for at, value := range section.Set {
		node, input, named := strings.Cut(at, ".")
		if _, held := section.request[node].Inputs[input]; !named || !held {
			t.Fatalf("the recording sets %s, which names no input of the section's request", at)
		}
		section.request[node].Inputs[input] = value
	}
	section.folder = filepath.Join(testcheck.Must(dataroot.Resolve())(t).References(), "comfy", "moss-ultra", run, slug)
	return section
}

// inputs are a node's inputs as the section's request gives them.
func (s comfySection) inputs(node string) map[string]any { return s.request[node].Inputs }

// latent is the latent the recorder saved after node, [1 128 36 64], by the SHA-256 the recording names.
func (s comfySection) latent(t *testing.T, node string) []float32 {
	t.Helper()
	for _, file := range s.Files {
		if file.Node != latentNode(node) {
			continue
		}
		path := filepath.Join(s.folder, file.Name)
		if sum := sha256.Sum256(testcheck.Must(os.ReadFile(path))(t)); hex.EncodeToString(sum[:]) != file.SHA256 {
			t.Fatalf("%s hashes %x; want the recorded %s", path, sum, file.SHA256)
		}
		source := testcheck.Must(safetensors.OpenFile(path))(t)
		defer source.Close()
		value := source.Tensors["latent_tensor"]
		if len(value.Shape) != 4 || value.Shape[0] != 1 || value.Shape[1] != 128 || value.Shape[2] != 36 || value.Shape[3] != 64 {
			t.Fatalf("%s holds a latent of shape %v; want [1 128 36 64]", path, value.Shape)
		}
		return testcheck.Must(safetensors.ReadF32(value))(t)
	}
	t.Fatalf("the recording keeps no latent of %s", node)
	return nil
}

// ultraPictureBytes is the picture the recorder gave the image sections, by its SHA-256.
func ultraPictureBytes(t testing.TB) []byte {
	t.Helper()
	path := filepath.Join(testcheck.Must(dataroot.Resolve())(t).References(), "comfy", "moss-ultra", "overgo-recorder-input.png")
	picture := testcheck.Must(os.ReadFile(path))(t)
	if sum := sha256.Sum256(picture); hex.EncodeToString(sum[:]) != ultraPicture {
		t.Fatalf("the recorder's picture hashes %x; want %s", sum, ultraPicture)
	}
	return picture
}

// latentNode is the node a recording names a saved latent by: the saver the recorder adds after the node.
func latentNode(node string) string { return "overgo-latent-" + node }
