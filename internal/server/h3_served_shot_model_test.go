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
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

func servedShotHandler(t *testing.T) (*Handler, string, []workflowControl) {
	t.Helper()
	live := testcheck.Must(dataroot.Resolve())(t)
	_, store := activated.Root(t)
	activated.Capability(t, store, live.References("bookstudio"), recipe.TaskVideoGen)
	h := openShotServer(t, store)
	t.Cleanup(func() { _ = h.Close() })

	listing := serveTestRequest(h, http.MethodGet, "/generation/capabilities", "")
	requireStatus(t, listing, http.StatusOK)
	var listed []WorkflowCapability
	testcheck.NoError(t, json.Unmarshal(listing.Body.Bytes(), &listed))
	if len(listed) != 1 || listed[0].Task != recipe.TaskVideoGen || listed[0].Refusal != "" {
		t.Fatalf("the fileset lists as %+v, not as one video capability a page can run", listed)
	}
	return h, live.RoleRoot(dataroot.RoleExperiments), listed[0].Controls
}

func requireShotSources(t *testing.T, h *Handler, url string, sent ...artifact.ID) {
	t.Helper()
	output := strings.TrimPrefix(url, "/artifacts/content?id=")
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

// TestServedH3Ref2VAShot draws BookStudio's two-pass reference shot through /v1/videos/generations from the live
// fileset, activated where it lies in a store of the test's own: the 22-frame shot TestMiniMaxH3Ref2VAParity holds to
// ComfyUI's recording, asked with the fields the route takes, with its two pictures and its bell taken in as
// attachments. The route is held to what a client sees of it: the recipe listed under the engine's name, and a clip
// at the refinement's canvas, which only the upscale and the second pass reach, of the frames asked for, moving,
// with sound, whose run records the references sent as its sources. The shot saves its tail, and the same request asked
// again is answered with the same clip, tail and drift numbers. A hop of 56 frames, the fewest that leave a body for
// the drift correction, continued from that stored tail and those numbers and conditioned through the Plato's Key
// (platos_key), as v14's hops are, is drawn whole, its tail saved as an overlapping hop's; a continuation without the
// numbers or of another overlap is refused. The hop opens on the first hop's 22 frames, which both of its passes keep:
// measured in levels of 255, it sits 1.03 from them, 4.2 where the second pass drew them again, and 21.7 where the 32B's
// was drawn with no continuation. How near the clip lies to ComfyUI's is the parity test's to hold, on the same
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
	h, experiments, _ := servedShotHandler(t)

	var sent []artifact.ID
	reference := func(role, kind string, path ...string) string {
		t.Helper()
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(append([]string{experiments}, path...)...)))(t)
		id := shotAttachment(t, h, kind, data)
		sent = append(sent, id)
		return `{"role":"` + role + `","label":"reference","path":"` + path[len(path)-1] + `","sha256":"` + id.DigestHex() + `"}`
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

	requireShotSources(t, h, first.URL, sent...)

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
	// near is the mean absolute difference of the hop's first frames from the first hop's, of 255, over every fourth
	// pixel each way.
	sum, count := 0.0, 0
	for index := range frames {
		for y := 0; y < refineHeight; y += 4 {
			for x := 0; x < refineWidth; x += 4 {
				r, g, b, _ := opens[index].At(x, y).RGBA()
				otherR, otherG, otherB, _ := pictures[index].At(x, y).RGBA()
				sum += math.Abs(float64(r)-float64(otherR)) + math.Abs(float64(g)-float64(otherG)) + math.Abs(float64(b)-float64(otherB))
				count += 3
			}
		}
	}
	near := sum / float64(count) / 257
	t.Logf("the continued hop opens %.2f levels from the first hop's frames", near)
	if !(near < 2) {
		t.Fatal("the continued hop does not open on the first hop's frames")
	}
}

// TestServedAvatarClip uses the fictional portrait and the early line of the shifted-pause pair. Shorten only
// the trailing silence to one sample past 54 frames. The model draws 56, the client must see 55.
func TestServedAvatarClip(t *testing.T) {
	// Serial: the shot needs the card.
	h, experiments, controls := servedShotHandler(t)
	driving := nativeControl(controls, "driving_audio")
	if driving.Type != workflowControlArtifact || driving.Media != "audio" || driving.Required || driving.Help == "" ||
		nativeControl(controls, "reference_1").Media != "image" || nativeControl(controls, "reference_audio_1").Media != "audio" ||
		nativeControl(controls, "prompt").Role != "prompt" || nativeControl(controls, "seed").Role != "seed" {
		t.Fatalf("missing speech-driven shot controls: %+v", controls)
	}
	dir := filepath.Join(experiments, "h3-video", "avatar-ines")
	portrait := shotAttachment(t, h, "image/png", testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "ines.png")))(t))
	raw := testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "early.wav")))(t)
	audio, _, err := media.DecodeAudio(t.Context(), raw, uint64(len(raw)))
	testcheck.NoError(t, err)
	const rate, fps = 44100, 24
	if audio.Format.SampleRate != rate || audio.Format.Channels != 1 || len(audio.Samples)*fps != 56*rate {
		t.Fatalf("unexpected source %v with %d samples", audio.Format, len(audio.Samples))
	}
	samples := audio.Samples[:54*rate/fps+1]
	line := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(samples, rate))(t))
	body := `{"engine":"minimax-h3-ref2va","mode":"t2v","seed":42,"platos_key":true,"fps":24,"format":"mp4",
		"width":320,"height":384,"refine_width":480,"refine_height":576,
		"prompt":"A steady frontal close-up of the woman in <Picture 1>. She speaks clearly to camera, pausing silently with her lips closed. Her head remains still. Static camera.",
		"reference_images":[{"role":"character","sha256":"` + portrait.DigestHex() + `"}],
		"driving_audio":{"role":"driving_audio","sha256":"` + line.DigestHex() + `"}}`
	shot := func() string {
		t.Helper()
		resp := serveTestRequest(h, http.MethodPost, "/v1/videos/generations", body)
		requireStatus(t, resp, http.StatusOK)
		var answer nativeImageResponse
		testcheck.NoError(t, json.Unmarshal(resp.Body.Bytes(), &answer))
		if len(answer.Data) != 1 || answer.Data[0].TailLatent.Valid() || answer.Data[0].DriftStats != nil {
			t.Fatalf("expected one standalone clip, got %s", resp.Body)
		}
		return answer.Data[0].URL
	}
	url := shot()
	clip := serveTestRequest(h, http.MethodGet, url, "")
	requireStatus(t, clip, http.StatusOK)
	if kind := clip.Header().Get("Content-Type"); kind != media.MP4MediaType {
		t.Fatalf("the clip is served as %q", kind)
	}
	requireAvatarTracks(t, clip.Body.Bytes(), samples)
	requireShotSources(t, h, url, portrait, line)
	if again := shot(); again != url {
		t.Fatalf("replayed %s, expected %s", again, url)
	}
	// JSONScalar replays before load. Equal output bytes alone would let a second deterministic draw pass.
	attempts := storedServingObservations(t, h.repository)
	loaded := func(attempt runrecord.ServingObservation) bool {
		for _, phase := range attempt.Phases {
			if phase.Phase == runrecord.PhaseLoad && phase.DurationNS > 0 {
				return true
			}
		}
		return false
	}
	if len(attempts) != 2 || !loaded(attempts[0]) || loaded(attempts[1]) || attempts[0].Run != attempts[1].Run {
		t.Fatalf("expected one draw followed by a stored answer: %+v", attempts)
	}
	t.Logf("portrait %s, line %s, clip %s, run %s", portrait, line, url, attempts[0].Run)
}

func openShotServer(t *testing.T, store *overgodb.Store) *Handler {
	t.Helper()
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent), 16)
	return testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
}

// Continue on a fresh handler and workspace, with only the saved artifacts
// available. The first 56 frames end between audio ticks. Check the PCM
// inside the delivered AAC tracks, before any chapter fade can mask a lag.
func TestH3ContinuationConsumers(t *testing.T) {
	// Serial: the two draws use one card and a private store.
	live := testcheck.Must(dataroot.Resolve())(t)
	picture := testcheck.Must(artifact.ReadContentFile(filepath.Join(live.RoleRoot(dataroot.RoleExperiments), "h3-still", "red", "output.png")))(t)
	_, store := activated.Root(t)
	activated.Capability(t, store, live.References("bookstudio"), recipe.TaskVideoGen)
	h := openShotServer(t, store)
	defer func() { testcheck.NoError(t, h.Close()) }()
	ref := shotAttachment(t, h, "image/png", picture)
	ask := func(mode string, n, seed int, extra string) nativeImageData {
		t.Helper()
		body := `{"engine":"minimax-h3-ref2va","mode":"` + mode + `","prompt":"The red ceramic teapot in <Picture 1> rotates slowly on a turntable. A quiet steady motor hum.","width":384,"height":224,"refine_width":576,"refine_height":320,"frames":` + strconv.Itoa(n) + `,"fps":24,"seed":` + strconv.Itoa(seed) + `,"format":"mp4","platos_key":true,"save_tail":true,` + extra + `"reference_images":[{"role":"prop","sha256":"` + ref.DigestHex() + `"}]}`
		resp := serveTestRequest(h, http.MethodPost, "/v1/videos/generations", body)
		requireStatus(t, resp, http.StatusOK)
		var answer nativeImageResponse
		testcheck.NoError(t, json.Unmarshal(resp.Body.Bytes(), &answer))
		if len(answer.Data) != 1 || !answer.Data[0].TailLatent.Valid() {
			t.Fatal("missing saved continuation", resp.Body)
		}
		return answer.Data[0]
	}
	first := ask("t2v", 56, 42, "")
	testcheck.NoError(t, h.Close())
	h = openShotServer(t, store)
	extra := `"continuation_latent_id":"` + first.TailLatent.String() + `","overlap_frames":22,"drift_stats":` + string(first.DriftStats) + `,`
	next := ask("continue", 39, 43, extra)
	if again := ask("continue", 39, 43, extra); again.URL != next.URL || again.TailLatent != next.TailLatent || next.TailLatent == first.TailLatent {
		t.Fatal("lost or stale continuation")
	}
	pcm := func(url string, n int) []float32 {
		t.Helper()
		clip := serveTestRequest(h, http.MethodGet, url, "")
		requireStatus(t, clip, http.StatusOK)
		shape := testcheck.Must(media.DecodeMP4Shape(clip.Body.Bytes()))(t)
		if shape.Frames != n || shape.FPS != 24 {
			t.Fatal(shape)
		}
		raw := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: []string{"-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-f", "f32le", "pipe:1"}, Stdin: clip.Body}))(t)
		samples := testcheck.Must(media.DecodeFloat32LE(raw))(t)
		if len(samples) < 2*(n*32000/24) {
			t.Fatal("truncated AAC", n, len(samples))
		}
		return samples
	}
	before, after := pcm(first.URL, 56), pcm(next.URL, 39)
	const from = 56*32000/24 - 22*32000/24
	for c := range 2 {
		var errors [3]float64
		for k, lag := range []int{0, -267, 267} {
			for j := 8000; j < 21000; j++ {
				d := float64(before[2*(from+j)+c] - after[2*(j+lag)+c])
				errors[k] += d * d
			}
		}
		t.Logf("channel %d squared error at 0 and ±267 samples %v", c, errors)
		if !(errors[0] < min(errors[1], errors[2])) {
			t.Fatal("served audio slipped a third of a tick")
		}
	}
}
