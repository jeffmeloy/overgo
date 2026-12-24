//go:build modeltest

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// TestServedH3Ref2VAShot draws BookStudio's two-pass reference shot through /v1/videos/generations from the live
// fileset, activated where it lies in a store of the test's own: the 22-frame shot TestMiniMaxH3Ref2VAParity holds to
// ComfyUI's recording, asked with the fields the route takes, with its two pictures and its bell taken in as
// attachments. The route is held to what a client sees of it: the recipe listed under the engine's name, and a clip
// at the refinement's canvas, which only the upscale and the second pass reach, of the frames asked for, moving,
// with sound, whose run records the references sent as its sources. How near the clip lies to ComfyUI's is the
// parity test's to hold, on the same passes; what the route refuses is the protocol test's, with no card.
func TestServedH3Ref2VAShot(t *testing.T) {
	// Serial: one shot's refinement fills the card, and no other model's test may hold it meanwhile.
	const (
		route                         = "/v1/videos/generations"
		width, height, frames, fps    = 960, 544, 22, 24
		refineWidth, refineHeight     = 1344, 768
		pictureKind, soundKind, mp4as = "image/png", "audio/wav", "mp4a"
	)
	live := testcheck.Must(dataroot.Resolve())(t)
	experiments := live.RoleRoot(dataroot.RoleExperiments)
	_, store := activated.Root(t)
	activated.Capability(t, store, live.References("bookstudio"), recipe.TaskVideoGen)
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	h := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = h.Close() })

	listing := serveTestRequest(h, http.MethodGet, "/generation/capabilities", "")
	requireStatus(t, listing, http.StatusOK)
	var listed []struct {
		Task    recipe.Task
		Refusal string
	}
	testcheck.NoError(t, json.Unmarshal(listing.Body.Bytes(), &listed))
	if len(listed) != 1 || listed[0].Task != recipe.TaskVideoGen || listed[0].Refusal != "" {
		t.Fatalf("the fileset lists as %+v, not as one video capability a page can run", listed)
	}

	var sent []artifact.ID
	reference := func(role, kind string, path ...string) string {
		t.Helper()
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(append([]string{experiments}, path...)...)))(t)
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: attachmentSchema}.OwnedContentBytes(data))(t)
		testcheck.NoError(t, h.publishAttachment(t.Context(), content))
		sent = append(sent, content.Descriptor.ID)
		return `{"role":"` + role + `","label":"reference","path":"` + path[len(path)-1] + `","sha256":"` + content.Descriptor.ID.DigestHex() + `"}`
	}
	body := `{"engine":"minimax-h3-ref2va","mode":"t2v","prompt":"The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",` +
		`"width":` + strconv.Itoa(width) + `,"height":` + strconv.Itoa(height) + `,"frames":` + strconv.Itoa(frames) + `,"fps":` + strconv.Itoa(fps) + `,"seed":42,"format":"mp4",` +
		`"refine_width":` + strconv.Itoa(refineWidth) + `,"refine_height":` + strconv.Itoa(refineHeight) + `,` +
		`"reference_images":[` + reference("character", pictureKind, "h3-still", "red", "output.png") + "," + reference("prop", pictureKind, "h3-still", "separate-seed", "output.png") + `],` +
		`"reference_audios":[` + reference("reference_audio", soundKind, "h3-video", "ref2va-sample", "bell.wav") + `]}`

	drawn := serveTestRequest(h, http.MethodPost, route, body)
	requireStatus(t, drawn, http.StatusOK)
	var answer nativeImageResponse
	testcheck.NoError(t, json.Unmarshal(drawn.Body.Bytes(), &answer))
	if len(answer.Data) != 1 {
		t.Fatalf("the shot answered %d clips: %s", len(answer.Data), drawn.Body.String())
	}
	clip := serveTestRequest(h, http.MethodGet, answer.Data[0].URL, "")
	requireStatus(t, clip, http.StatusOK)
	if kind := clip.Header().Get("Content-Type"); kind != media.MP4MediaType {
		t.Fatalf("the clip is served as %q", kind)
	}

	// Twice the frames asked for leaves room for a clip that holds more to be seen holding more.
	pictures := testcheck.Must(media.DecodeEncodedVideo(t.Context(), clip.Body.Bytes(), "", fps, 2*frames))(t)
	if len(pictures) != frames || pictures[0].Bounds().Dx() != refineWidth || pictures[0].Bounds().Dy() != refineHeight {
		t.Fatalf("the clip holds %d frames of %v, not %d of %dx%d", len(pictures), pictures[0].Bounds().Size(), frames, refineWidth, refineHeight)
	}
	if !bytes.Contains(clip.Body.Bytes(), []byte(mp4as)) {
		t.Fatal("the clip holds no AAC audio track")
	}
	moved := false
	for y := range refineHeight {
		for x := range refineWidth {
			moved = moved || pictures[0].At(x, y) != pictures[frames-1].At(x, y)
		}
	}
	if !moved {
		t.Fatal("the clip's last frame is its first")
	}

	output := strings.TrimPrefix(answer.Data[0].URL, "/artifacts/content?id=")
	page := serveTestRequest(h, http.MethodGet, "/artifacts/lineage?id="+output, "")
	requireStatus(t, page, http.StatusOK)
	var lineage artifactLineageResponse
	testcheck.NoError(t, json.Unmarshal(page.Body.Bytes(), &lineage))
	read := map[artifact.ID]bool{}
	for _, producer := range lineage.Producers {
		for _, input := range producer.Inputs {
			read[input.ID] = true
		}
	}
	for _, id := range sent {
		if !read[id] {
			t.Fatalf("the clip's runs do not name the reference %s among what they read: %+v", id, lineage.Producers)
		}
	}
}
