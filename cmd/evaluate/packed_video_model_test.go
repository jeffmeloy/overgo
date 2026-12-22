//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Compare the actual audio and video of both endpoint and text requests.
// The saved jobs fix the budgets. Live velocity checks cover the streamer.
func TestVideoOffloadStaysWithinVRAMAndMatchesResident(t *testing.T) {
	t.Run("delivery", checkH3WebMClocksAndResources)
	t.Run("offload", checkVideoOffload)
}

func checkVideoOffload(t *testing.T) {
	root := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http", "h3")
	checkStillFiles(t, root, "warm-draws.sha256", "f26e3756edf9785c44269dde0767ef3f41f94167a78d5932575670559c291995")
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	for _, c := range []struct {
		cap, full, manifest string
		gib                 int
	}{
		{"cap12-56", "warm56", "6e228bb805fba67e2d0ce5adff7dba0347333fcc121cedb0cebd929dfbff26be", 12},
		{"cap16-124", "warm124", "dd946c72c2919e265198130b07d837fe1735469770a57af4a34af1d5d36c9481", 16},
	} {
		checkStillFiles(t, root, c.cap+".sha256", c.manifest)
		var capped, resident httpDraws
		capped.readResources(t, filepath.Join(root, c.cap))
		resident.readResources(t, filepath.Join(root, c.full))
		t.Logf("%s %+v vs resident %+v", c.cap, capped, resident)
		if capped.CardMiB >= resident.CardMiB || capped.CardMiB > c.gib<<10 {
			t.Fatal("missing peak reduction or exceeded cap")
		}
		log := testcheck.Must(artifact.ReadContentFile(filepath.Join(root, c.cap, "server.log")))(t)
		draws := 0
		for line := range strings.Lines(string(log)) {
			if !strings.HasPrefix(line, "placement ") {
				continue
			}
			value := func(name string) uint64 {
				_, tail, ok := strings.Cut(line, name+":")
				if !ok {
					t.Fatalf("missing %s", name)
				}
				n, _, _ := strings.Cut(tail, " ")
				return testcheck.Must(strconv.ParseUint(strings.TrimRight(n, "}"), 10, 64))(t)
			}
			pinned, up, down := value("PinnedHostBytes"), value("HostToDeviceBytes"), value("DeviceToHostBytes")
			if pinned == 0 || pinned != value("StreamedBlocks")*value("BlockBytes") || up < 4*pinned || down == 0 {
				t.Fatal("missing four steps of block transfers")
			}
			t.Logf("DiT pinned %d, uploaded %d, downloaded %d", pinned, up, down)
			draws++
		}
		if draws != 2 {
			t.Fatal("missing placement report")
		}
		for _, seed := range []string{"42", "43"} {
			request := func(dir string) json.RawMessage {
				var job struct{ Request json.RawMessage }
				testcheck.NoError(t, jsonfile.Decode(filepath.Join(root, dir, seed+".json"), &job))
				return job.Request
			}
			if !bytes.Equal(request(c.cap), request(c.full)) {
				t.Fatal("different requests")
			}
			decode := func(dir string) []byte {
				return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Args: []string{"-v", "error", "-i", filepath.Join(root, dir, seed+".webm"), "-map", "0:v", "-map", "0:a", "-f", "streamhash", "-hash", "sha256", "-"}}))(t)
			}
			a, b := decode(c.cap), decode(c.full)
			if !bytes.Contains(a, []byte("#media_type 1: audio")) || !bytes.Equal(a, b) {
				t.Fatalf("changed decoded tracks for %s seed %s", c.cap, seed)
			}
		}
	}
}

// Replay the matched draws without rerunning inference. This compares the
// delivery clocks and resources only. Content agreement is a separate check.
func checkH3WebMClocksAndResources(t *testing.T) {
	root := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http", "h3")
	for _, c := range []struct {
		frames                   int
		native, result, baseline string
	}{
		{56, "gridpair56", "76127fa3ee3ed608731e84a4ae93826fa5409b0c9f103cff5b60ae350ab006f1", "39edc03b8aa53b7cbc0b5c043d0626077a47ce0850acf3550dd5a2312e3ba458"},
		{124, "tiled124", "ee18c11a900b514465d3c45841376833b2824fd2382e1cb173c983ff149a0fc6", "8b63e1fd70b2c383a9a14e1b0766119c039fce013a01df6386e0219d39743887"},
	} {
		length := strconv.Itoa(c.frames)
		checkStillFiles(t, root, "clips"+length+".sha256", c.baseline)
		checkStillFiles(t, root, c.native+".sha256", c.result)
		dirs := []string{filepath.Join(root, c.native), filepath.Join(root, "reference"+length)}
		var resources [2]httpDraws
		for i, dir := range dirs {
			resources[i].readResources(t, dir)
		}
		t.Logf("%d frames native/reference peaks %d/%d MiB", c.frames, resources[0].CardMiB, resources[1].CardMiB)
		if resources[0].CardMiB > resources[1].CardMiB {
			t.Fatal("higher native peak VRAM")
		}
		for _, seed := range []string{"42", "43"} {
			var draws [2]struct {
				Request json.RawMessage
				Setup   time.Duration `json:"setup_ns"`
				Render  time.Duration `json:"render_ns"`
				Warm    bool
			}
			var audio [2]float64
			for i, dir := range dirs {
				draw := &draws[i]
				testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, seed+".json"), draw))
				if draw.Warm != (seed == "43") || min(draw.Setup, draw.Render) <= 0 || len(draw.Request) == 0 {
					t.Fatalf("missing or wrong startup state %s/%s", dir, seed)
				}
				audio[i] = h3TrackSeconds(t, filepath.Join(dir, seed+".webm"), c.frames, i == 0)
			}
			a, b := draws[0], draws[1]
			t.Logf("seed %s render %s/%s setup %s/%s audio %.6f/%.6f video %.6f", seed, a.Render, b.Render, a.Setup, b.Setup, audio[0], audio[1], float64(c.frames)/24)
			if !bytes.Equal(a.Request, b.Request) || a.Render > b.Render || !a.Warm && a.Setup+a.Render > b.Setup+b.Render {
				t.Fatalf("unmatched request, slower delivery for seed %s", seed)
			}
		}
	}
}

func h3TrackSeconds(t *testing.T, path string, frames int, native bool) float64 {
	t.Helper()
	var probe struct {
		Streams []struct {
			Codec                   string `json:"codec_name"`
			FPS                     string `json:"avg_frame_rate"`
			Rate                    string `json:"sample_rate"`
			Width, Height, Channels int
		}
		Frames []struct {
			Index   int    `json:"stream_index"`
			PTS     string `json:"pts_time"`
			Samples int    `json:"nb_samples"`
		}
	}
	raw := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: "ffprobe", Args: []string{"-v", "error", "-show_entries", "stream=codec_name,width,height,avg_frame_rate,sample_rate,channels:frame=stream_index,pts_time,nb_samples", "-of", "json", path}}))(t)
	testcheck.NoError(t, json.Unmarshal(raw, &probe))
	video, audio, rate := "vp8", "pcm_s16le", 32000
	if native {
		video, audio, rate = "vp9", "opus", 48000
	}
	if len(probe.Streams) != 2 {
		t.Fatalf("%s expected two streams", path)
	}
	v, a := probe.Streams[0], probe.Streams[1]
	if v.Codec != video || v.Width != 864 || v.Height != 480 || v.FPS != "24/1" || a.Codec != audio || a.Rate != strconv.Itoa(rate) || a.Channels != 2 {
		t.Fatalf("%s unexpected tracks %+v", path, probe.Streams)
	}
	tick := time.Millisecond.Seconds()
	sampleRate := testcheck.Must(strconv.Atoi(a.Rate))(t)
	var pictures, samples int
	var skew float64
	for _, f := range probe.Frames {
		pts := testcheck.Must(strconv.ParseFloat(f.PTS, 64))(t)
		if f.Index == 0 {
			if math.Abs(pts-float64(pictures)/24) > tick {
				t.Fatalf("%s picture %d at %g", path, pictures, pts)
			}
			pictures++
		} else {
			if f.Index != 1 || f.Samples <= 0 {
				t.Fatalf("%s invalid audio frame %+v", path, f)
			}
			skew = max(skew, math.Abs(pts-float64(samples)/float64(sampleRate)))
			samples += f.Samples
		}
	}
	// The 56-frame source emits 2.325s. Its PCM packets follow picture
	// timestamps. Native packets must follow the decoded samples to one tick.
	seconds := float64(samples) / float64(sampleRate)
	want := float64(frames) / 24
	if frames == 56 {
		want = 2.325
	}
	if pictures != frames || math.Abs(seconds-want) > 1/float64(sampleRate) || native && skew > tick || skew > tick+float64(frames)/24-want {
		t.Fatalf("%s pictures %d audio %g max timestamp error %g", path, pictures, seconds, skew)
	}
	return seconds
}
