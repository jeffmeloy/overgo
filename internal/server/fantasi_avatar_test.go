package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestAvatarClientRoundTrip(t *testing.T) {
	// Serial: studioFixture sets the data root for FFmpeg.
	png, wav, clip := avatarClipFixture(t)
	sound, _, err := media.DecodeAudio(t.Context(), wav, uint64(len(wav)))
	testcheck.NoError(t, err)
	requireAvatarTracks(t, clip, sound.Samples)
	testFantasiAvatarRoundTrip(t, png, wav, clip)
	testBookStudioAvatarRoundTrip(t, png, wav, clip)
}

// Match TestServedAvatarClip's clock without a model. One sample past frame 54
// needs 55 displayed frames, although the renderer draws 56.
func avatarClipFixture(t *testing.T) (png, wav, mp4 []byte) {
	t.Helper()
	const rate = 44100
	pcm := make([]float32, 54*rate/24+1)
	for i := range pcm {
		pcm[i] = float32(0.25 * math.Sin(2*math.Pi*440*float64(i)/rate))
	}
	wav = testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t)
	png = syntheticSolidPNG(t, 480, 576, color.RGBA{R: 80, G: 120, B: 160, A: 255})
	dir := t.TempDir()
	still, clip := filepath.Join(dir, "portrait.png"), filepath.Join(dir, "clip.mp4")
	testcheck.NoError(t, os.WriteFile(still, png, 0600))
	out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
		Path: testcheck.Must(media.FFmpeg())(t), Stdin: bytes.NewReader(wav),
		Args: []string{"-loop", "1", "-framerate", "24", "-i", still, "-i", "pipe:0", "-vf", "trim=end_frame=55",
			"-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", clip},
	})
	if err != nil {
		t.Fatalf("avatar fixture: %v: %s", err, out)
	}
	return png, wav, testcheck.Must(os.ReadFile(clip))(t)
}

func testFantasiAvatarRoundTrip(t *testing.T, png, wav, clip []byte) {
	t.Helper()
	h, id := videoOutputFixture(t, media.MP4MediaType, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	model := &ws.capabilities[0]
	root := t.TempDir()
	files, _ := latentvideo.Ref2VAFiles(root)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(files.Transformer), 0700))
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	model.Controls, model.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, root)
	model.Verification = modelrecipe.StateVerified
	save := func(kind string, data []byte) artifact.ID {
		t.Helper()
		response := intakeRequest(h, kind, string(data))
		requireStatus(t, response, http.StatusOK)
		var saved struct{ ID artifact.ID }
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &saved))
		return saved.ID
	}
	picture, line := save(media.PNGMediaType, png), save(media.WAVMediaType, wav)
	h.config.APIKey = testAPIKey
	call := fantasiCalls(t, h)
	base := "/local-ai/" + id.DigestHex() + "/sdcpp/v1/"
	// d68ae03's picker can only save WebM. Only an explicit recipe selection
	// should offer the MP4 extension to Generator::makeVideo.
	if bytes.Contains(call("GET", "/local-ai/models.json", "", testBearerToken, 200), []byte(id.DigestHex())) {
		t.Fatal("MP4-only recipe offered as an ordinary WebM model")
	}
	caps := call("GET", base+"capabilities", "", testBearerToken, 200)
	if !bytes.Contains(caps, []byte(`"driving_audio":true`)) || !bytes.Contains(caps, []byte(`"loras":[]`)) {
		t.Fatalf("avatar capabilities %s", caps)
	}
	body := fmt.Sprintf(`{"prompt":"The woman in <Picture 1> speaks.","width":320,"height":384,"refine_width":480,"refine_height":576,
		"platos_key":true,"fps":24,"seed":42,"output_format":"mp4","vae_tiling_params":{"enabled":true},"lora":[],"init_image":%q,"driving_audio":%q}`, picture, line)
	for _, change := range [][2]string{
		{line.String(), picture.String()}, {picture.String(), line.String()}, {picture.String(), ""},
		{"mp4", "webm"}, {`"fps":24`, `"video_frames":56,"fps":24`}, {`"driving_audio"`, `"reference_audio_1"`},
	} {
		call("POST", base+"vid_gen", strings.Replace(body, change[0], change[1], 1), testBearerToken, 400)
	}
	if len(h.operations.List()) != 0 {
		t.Fatal("invalid performance submitted work")
	}
	var history string
	for i, init := range []string{picture.String(), base64.StdEncoding.EncodeToString(png)} {
		var job struct {
			ID      artifact.ID
			Created int64
		}
		started := time.Now().UnixMilli()
		testcheck.NoError(t, json.Unmarshal(call("POST", base+"vid_gen", strings.Replace(body, picture.String(), init, 1), testBearerToken, 202), &job))
		if job.Created < started || job.Created > time.Now().UnixMilli() {
			t.Fatalf("job timestamp %d outside submission", job.Created)
		}
		if status := testcheck.Must(h.operations.Wait(t.Context(), job.ID))(t); status.State != operation.StateCompleted || status.Recipe != id {
			t.Fatalf("avatar job %+v", status)
		}
		var shot latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(ws.inputs[i], &shot))
		if !slices.Equal(ws.sources, []artifact.ID{picture, line}) || shot.Picture1 != picture || shot.DrivingAudio != line ||
			bytes.Contains(ws.inputs[i], []byte(`"frames"`)) || shot.Sound1.Valid() || shot.Seed != 42 || !shot.PlatosKey || shot.RefineWidth != 480 || shot.RefineHeight != 576 {
			t.Fatalf("sources %v, shot %s", ws.sources, ws.inputs[i])
		}
		var done struct {
			Created int64
			Status  string
			Result  struct {
				Format string `json:"output_format"`
				MIME   string `json:"mime_type"`
				Frames int    `json:"frame_count"`
				FPS    int
				URL    string
				Clip   []byte `json:"b64_json"`
			}
		}
		testcheck.NoError(t, json.Unmarshal(call("GET", base+"jobs/"+job.ID.String(), "", testBearerToken, 200), &done))
		v := done.Result
		wantURL := "/artifacts/content?id=" + url.QueryEscape(ws.completion[recipe.TaskVideoGen].Outputs[0].String())
		if done.Status != "completed" || done.Created != job.Created || v.URL != wantURL || v.Format != "mp4" ||
			v.MIME != media.MP4MediaType || v.Frames != 55 || v.FPS != 24 || !bytes.Equal(v.Clip, clip) {
			t.Fatalf("avatar result %s at %d, %s %s %s, %d frames at %d fps", done.Status, done.Created, v.URL, v.Format, v.MIME, v.Frames, v.FPS)
		}
		history = v.URL
	}
	// The history URL must survive loss of the operation manager and poll settings.
	reloaded := testcheck.Must(New(Config{Repository: h.repository, APIKey: testAPIKey}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = reloaded.Close() })
	req := httptest.NewRequest(http.MethodGet, history, nil)
	req.Header.Set("Authorization", testBearerToken)
	response := httptest.NewRecorder()
	reloaded.ServeHTTP(response, req)
	requireStatus(t, response, http.StatusOK)
	if response.Header().Get("Content-Type") != media.MP4MediaType || !bytes.Equal(response.Body.Bytes(), clip) {
		t.Fatal("reloaded history lost the clip")
	}
}

func requireAvatarTracks(t *testing.T, clip []byte, samples []float32) {
	t.Helper()
	const rate, fps = 44100, 24
	shape := testcheck.Must(media.DecodeMP4Shape(clip))(t)
	if shape != (media.MP4Shape{Width: 480, Height: 576, Frames: 55, FPS: fps}) {
		t.Fatalf("unexpected trimmed clip shape %+v", shape)
	}
	run := func(path string, args ...string) []byte {
		t.Helper()
		result, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: path, Args: args, Stdin: bytes.NewReader(clip)})
		if err != nil {
			t.Fatalf("%s: %v: %s", path, err, result)
		}
		return result
	}
	var probe struct {
		Streams []struct {
			Kind     string  `json:"codec_type"`
			Start    float64 `json:"start_time,string"`
			Duration float64 `json:"duration,string"`
			Rate     string  `json:"sample_rate"`
			Channels int
		}
	}
	testcheck.NoError(t, json.Unmarshal(run("ffprobe", "-v", "error", "-show_entries",
		"stream=codec_type,start_time,duration,sample_rate,channels", "-of", "json", "pipe:0"), &probe))
	if len(probe.Streams) != 2 || probe.Streams[0].Kind != "video" || probe.Streams[1].Kind != "audio" ||
		probe.Streams[1].Rate != strconv.Itoa(rate) || probe.Streams[1].Channels != 1 {
		t.Fatalf("expected one video track and the source audio format: %+v", probe.Streams)
	}
	for _, track := range probe.Streams {
		testcheck.RequireClose(t, track.Kind+" start", track.Start, 0, 1.0/float64(shape.FPS))
		testcheck.RequireClose(t, track.Kind+" end", track.Start+track.Duration, float64(len(samples))/rate, 1.0/float64(shape.FPS))
	}
	// Check speech itself at the original sample positions. Bound the AAC error to less than half the distance
	// to silence or to a doubled recording, so the decoded signal is closer to a single copy than either.
	decoded := testcheck.Must(media.DecodeFloat32LE(run(testcheck.Must(media.FFmpeg())(t), "-v", "error",
		"-i", "pipe:0", "-map", "0:a:0", "-f", "f32le", "pipe:1")))(t)
	if len(decoded) < len(samples) {
		t.Fatalf("audio cut short: %d of %d samples", len(decoded), len(samples))
	}
	var residual, signal float64
	for i, v := range samples {
		d := float64(decoded[i] - v)
		residual += d * d
		signal += float64(v) * float64(v)
	}
	if !(4*residual < signal) {
		t.Fatalf("decoded speech residual %g, source energy %g", residual, signal)
	}
	// Compare onset and end above the measured RMS codec error.
	noise := math.Sqrt(residual / float64(len(samples)))
	span := func(pcm []float32) (first, last int) {
		first = len(pcm)
		for i, sample := range pcm {
			if math.Abs(float64(sample)) > noise {
				first, last = min(i, first), i
			}
		}
		return first, last
	}
	start, end := span(samples)
	gotStart, gotEnd := span(decoded)
	if start >= end || math.Abs(float64(gotStart-start))*fps > rate || math.Abs(float64(gotEnd-end))*fps > rate {
		t.Fatalf("source speech at samples %d–%d, served at %d–%d", start, end, gotStart, gotEnd)
	}
}
