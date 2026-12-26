//go:build modeltest

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Recorded BookStudio take in experiments/h3-video/recorded-take. The MP4s identify what the viewer
// sees, but do not identify seeds or either sampling pass. Stream duration
// measures missing coverage, not lip sync. YDIF measures frame change, which
// can include lighting changes as well as motion.
func TestH3RecordedTake(t *testing.T) {
	dir := filepath.Join(testcheck.Must(dataroot.Resolve())(t).RoleRoot(dataroot.RoleExperiments), "h3-video", "recorded-take")
	probe := func(out any, args ...string) {
		t.Helper()
		raw := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: "ffprobe", Dir: dir, Args: append([]string{"-v", "error", "-of", "json"}, args...)}))(t)
		testcheck.NoError(t, json.Unmarshal(raw, out))
	}
	const hold, cycle = 22, 17
	var previous float64
	for i, want := range []struct {
		digest                            string
		frames, samples                   int
		luma, saturation, join, tailRatio float64
	}{
		{"92f4a8ed560de3312d78993b64814cbcf225d1e76e9607e812e68c777dd05241", 73, 97333, 120.580, 5.693, 0, .939},
		{"8b3df8158db60f2bc0549b23851b3a910cbd35e35a4ba8d93a824bbef2b26f26", 107, 142400, 123.575, 6.571, -.284, 1.486},
		{"33a2c227ff61735a28186f34fbfa970b05b88e11356936ad725c0388041081cf", 107, 142400, 125.344, 6.204, -1.307, 1.145},
		{"59a20376aa31e76d20e7f12daa33c40d518ec1ae1ba491d5c8dd81348497c615", 107, 142400, 125.377, 6.907, -.420, .702},
		{"690503585441530c710ef3eba6124c1c8b2386b8efce9332d81caaa8b935a3cf", 107, 142400, 119.388, 7.432, -.431, 1.086},
	} {
		name := fmt.Sprintf("s%02d.mp4", i+1)
		path := filepath.Join(dir, name)
		pinShotFixtures(t, map[string]string{path: want.digest})
		format, n, err := spliceInput(t.Context(), path, false)
		testcheck.NoError(t, err)
		if n != want.frames || format.Width != 1344 || format.Height != 768 {
			t.Fatalf("%s changed picture track %d %+v", name, n, format)
		}
		var audio struct {
			Streams []struct {
				Rate     string `json:"sample_rate"`
				Clock    string `json:"time_base"`
				Channels int
				Start    int `json:"start_pts"`
				Samples  int `json:"duration_ts"`
			}
		}
		probe(&audio, "-select_streams", "a", "-show_entries", "stream=duration_ts,start_pts,sample_rate,time_base,channels", name)
		if len(audio.Streams) != 1 {
			t.Fatalf("%s audio streams %d", name, len(audio.Streams))
		}
		a := audio.Streams[0]
		if a.Clock != "1/32000" || a.Rate != "32000" || a.Start != 0 || a.Channels != 2 || a.Samples != want.samples {
			t.Fatalf("%s audio %+v", name, a)
		}
		var video struct {
			Frames []struct {
				Tags struct {
					Y float64 `json:"lavfi.signalstats.YAVG,string"`
					S float64 `json:"lavfi.signalstats.SATAVG,string"`
					D float64 `json:"lavfi.signalstats.YDIF,string"`
				}
			}
		}
		probe(&video, "-f", "lavfi", "-i", "movie="+name+",signalstats", "-show_entries", "frame_tags=lavfi.signalstats.SATAVG,lavfi.signalstats.YAVG,lavfi.signalstats.YDIF")
		if len(video.Frames) != n {
			t.Fatalf("%s decoded %d frames", name, len(video.Frames))
		}
		from := 0
		var luma, sat, join, tail, before float64
		if i > 0 {
			from = hold
			join = video.Frames[from].Tags.Y - previous
		}
		for j := from; j < n; j++ {
			m := video.Frames[j].Tags
			luma += m.Y
			sat += m.S
			if j >= n-cycle {
				tail += m.D
			} else if j >= n-2*cycle {
				before += m.D
			}
		}
		previous = video.Frames[n-1].Tags.Y
		luma /= float64(n - from)
		sat /= float64(n - from)
		ratio := tail / before
		t.Logf("%s kept=%d Y=%.3f saturation=%.3f join=%+.3f tail/previous=%.3f audio short=%.3fms", name, n-from, luma, sat, join, ratio, 1000*(float64(n)/24-float64(a.Samples)/32000))
		// Compare at the precision recorded above, including the sign of the join.
		for _, pair := range [][2]float64{{luma, want.luma}, {sat, want.saturation}, {join, want.join}, {ratio, want.tailRatio}} {
			if math.Round(pair[0]*1000) != math.Round(pair[1]*1000) {
				t.Fatalf("%s got %.6f, want %.3f", name, pair[0], pair[1])
			}
		}
	}
}
