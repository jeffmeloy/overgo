//go:build modeltest

package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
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
// with sound, whose run records the references sent as its sources. The shot saves its tail, and the same request asked
// again is answered with the same clip, tail and drift numbers. A hop of 56 frames, the fewest that leave a body for
// the drift correction, continued from that stored tail and those numbers and conditioned through the Plato's Key
// (platos_key), as v14's hops are, is drawn whole, its tail saved as an overlapping hop's; a continuation without the
// numbers or of another overlap is refused. The hop opens on the first hop's 22 frames in their order: measured in
// levels of 255, it sits 4.2 from them and 8.5 from them in reverse, and 21.7 where the 32B's was drawn with no
// continuation. How near the clip lies to ComfyUI's is the parity test's to hold, on the same
// passes, and a continued hop's TestMiniMaxH3GuidedShot's; what else the route refuses is the protocol test's, with no
// card.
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
	references := `"reference_images":[` + reference("character", pictureKind, "h3-still", "red", "output.png") + "," + reference("prop", pictureKind, "h3-still", "separate-seed", "output.png") + `],` +
		`"reference_audios":[` + reference("reference_audio", soundKind, "h3-video", "ref2va-sample", "bell.wav") + `]`
	shot := func(mode string, frames int, continued string) *httptest.ResponseRecorder {
		return serveTestRequest(h, http.MethodPost, route, `{"engine":"minimax-h3-ref2va","mode":"`+mode+`","prompt":"The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1>.",`+
			`"width":`+strconv.Itoa(width)+`,"height":`+strconv.Itoa(height)+`,"frames":`+strconv.Itoa(frames)+`,"fps":`+strconv.Itoa(fps)+`,"seed":42,"format":"mp4",`+
			`"refine_width":`+strconv.Itoa(refineWidth)+`,"refine_height":`+strconv.Itoa(refineHeight)+`,"save_tail":true,`+continued+references+`}`)
	}
	// drawnClip is a shot's one clip as the route answers it, decoded at most to twice the frames asked for, which
	// leaves room for a clip that holds more to be seen holding more.
	drawnClip := func(drawn *httptest.ResponseRecorder, frames int) (nativeImageData, []image.Image) {
		t.Helper()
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
		pictures := testcheck.Must(media.DecodeEncodedVideo(t.Context(), clip.Body.Bytes(), "", fps, 2*frames))(t)
		if len(pictures) != frames || pictures[0].Bounds().Dx() != refineWidth || pictures[0].Bounds().Dy() != refineHeight {
			t.Fatalf("the clip holds %d frames of %v, not %d of %dx%d", len(pictures), pictures[0].Bounds().Size(), frames, refineWidth, refineHeight)
		}
		if !bytes.Contains(clip.Body.Bytes(), []byte(mp4as)) {
			t.Fatal("the clip holds no AAC audio track")
		}
		return answer.Data[0], pictures
	}
	// segment is what the stored tail a shot answered says of its hop, as SGUN's latent_io writes it.
	segment := func(made nativeImageData) string {
		t.Helper()
		tail := serveTestRequest(h, http.MethodGet, "/artifacts/content?id="+made.TailLatent.String(), "")
		requireStatus(t, tail, http.StatusOK)
		raw := tail.Body.Bytes()
		var header struct {
			Metadata map[string]string `json:"__metadata__"`
		}
		testcheck.NoError(t, json.Unmarshal(raw[8:8+binary.LittleEndian.Uint64(raw)], &header))
		return header.Metadata["segment_info"]
	}

	first, pictures := drawnClip(shot("t2v", frames, ""), frames)
	moved := false
	for y := range refineHeight {
		for x := range refineWidth {
			moved = moved || pictures[0].At(x, y) != pictures[frames-1].At(x, y)
		}
	}
	if !moved {
		t.Fatal("the clip's last frame is its first")
	}

	output := strings.TrimPrefix(first.URL, "/artifacts/content?id=")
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

	if again, _ := drawnClip(shot("t2v", frames, ""), frames); again.URL != first.URL || again.TailLatent != first.TailLatent || !bytes.Equal(again.DriftStats, first.DriftStats) {
		t.Fatalf("the shot asked for again answered %+v, not the %+v it drew", again, first)
	}

	// A continued hop from the first hop's stored tail and drift numbers, as BookStudio's v14 chains them; one without
	// the numbers, or of another overlap, is refused before the card is taken.
	if seg := segment(first); seg != `{"context_frames": 22, "overlap_frames": 0}` {
		t.Fatalf("the first hop saved a tail of %s", seg)
	}
	const hop = 56
	continuation := `"continuation_latent_id":"` + first.TailLatent.String() + `",`
	for _, refused := range []string{continuation + `"overlap_frames":22,`, continuation + `"overlap_frames":21,"drift_stats":` + string(first.DriftStats) + `,`} {
		if drawn := shot("continue", hop, refused); drawn.Code == http.StatusOK || !strings.Contains(drawn.Body.String(), "overlap_frames 22") {
			t.Fatalf("a continuation of %s answered %d: %s", refused, drawn.Code, drawn.Body.String())
		}
	}
	continued, opens := drawnClip(shot("continue", hop, continuation+`"platos_key":true,"overlap_frames":22,"drift_stats":`+string(first.DriftStats)+`,`), hop)
	if seg := segment(continued); seg != `{"context_frames": 22, "overlap_frames": 22}` || continued.DriftStats != nil {
		t.Fatalf("the continued hop saved a tail of %s with drift numbers %s", seg, continued.DriftStats)
	}
	// apart is the mean absolute difference of two clips' first frames, of 255, over every fourth pixel each way.
	apart := func(left, right []image.Image) float64 {
		sum, count := 0.0, 0
		for index := range frames {
			for y := 0; y < refineHeight; y += 4 {
				for x := 0; x < refineWidth; x += 4 {
					r, g, b, _ := left[index].At(x, y).RGBA()
					otherR, otherG, otherB, _ := right[index].At(x, y).RGBA()
					sum += math.Abs(float64(r)-float64(otherR)) + math.Abs(float64(g)-float64(otherG)) + math.Abs(float64(b)-float64(otherB))
					count += 3
				}
			}
		}
		return sum / float64(count) / 257
	}
	reversed := slices.Clone(pictures)
	slices.Reverse(reversed)
	near, far := apart(opens, pictures), apart(opens, reversed)
	t.Logf("the continued hop opens %.2f levels from the first hop's frames and %.2f from them in reverse", near, far)
	if !(near < far) {
		t.Fatal("the continued hop does not open on the first hop's frames")
	}
}
