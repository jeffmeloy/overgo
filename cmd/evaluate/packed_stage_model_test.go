//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// Compare only the paired seed window. On the first request Klein binds
// transformer weights concurrently with prompt encoding. The next caption
// binds the retained encoder after the decoder has established its peak.
// Neither interval estimates the cost of changing a prompt in steady state.
func TestEncoderStageShareAgainstBaseline(t *testing.T) {
	base := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http")
	checkStillFiles(t, filepath.Join(base, "encoder-planes"), "draws.sha256", "7b45175f17c75a51577839da91aafd0ee2dc0965f806ec038770d06d7eb57499")
	for _, c := range []struct {
		name, pin string
		steps     int
	}{
		{"klein", "95c59dba93e920558ae7b9200558ef389152573ab3831d40c489e1fd0f789fd5", 4},
		{"z", "9ea5c2a529cc736321e0c516529135dda60faa4947b21e754d5f2f7546f454a9", 8},
	} {
		checkStillFiles(t, base, c.name+"-open.sha256", c.pin)
		a, b := filepath.Join(base, "encoder-planes", c.name), filepath.Join(base, c.name+"-open-reference")
		x := readStageShares(t, a, [3]string{"{encode prompt ", "{velocity ", "{VAE "})
		y := readStageShares(t, b, [3]string{"get_learned_condition completed, taking ", "sampling completed, taking ", "decode_first_stage completed, taking "})
		pin := func(dir string) []byte {
			return testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "pin.json")))(t)
		}
		if !bytes.Equal(pin(a), pin(b)) {
			t.Fatal("different server pins")
		}
		for i := range x {
			if !bytes.Equal(x[i].Request, y[i].Request) {
				t.Fatal("mismatched stage requests")
			}
		}
		native, stock := readHTTPDraws(t, a, c.steps), readHTTPDraws(t, b, c.steps)
		t.Logf("%s native startup %v, session open %v, server startup %v, tensor loading %v", c.name, native.Ready, native.SessionLoad, stock.Ready, stock.TensorLoad)
		// This is a delta between requests, including any other live
		// allocations. Do not attribute the whole difference to weights.
		t.Logf("%s native peak change after rebind %+d MiB, server %+d MiB", c.name, x[1].peak-x[0].peak, y[1].peak-y[0].peak)
		// A perfect replacement could at most remove the whole encode.
		// Screen only where this exceeds the entire paired steady jitter.
		spread := func(r [4]stageReading) time.Duration { return (r[3].Render - r[2].Render).Abs() }
		jitter := max(spread(x), spread(y))
		ceiling := min(x[2].wall[0], x[3].wall[0])
		t.Logf("%s steady encoder ceiling %v, larger observed spread %v, screen %t", c.name, ceiling, jitter, ceiling > jitter)
		if ceiling <= jitter {
			t.Logf("stop before fitting %s unless tier fit changes", c.name)
		}
	}
}

type stageReading struct {
	Request json.RawMessage
	Render  time.Duration `json:"render_ns"`
	Started time.Time
	wall    [3]time.Duration
	peak    int
}

func readStageShares(t *testing.T, dir string, labels [3]string) (out [4]stageReading) {
	t.Helper()
	read := func(name string) string {
		return string(testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t))
	}
	log := read("server.log")
	for i := range out {
		r := &out[i]
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, strconv.Itoa(42+i)+".json"), r))
		for j, label := range labels {
			_, rest, ok := strings.Cut(log, label)
			if !ok {
				t.Fatalf("missing stage %s in %s", label, dir)
			}
			var v string
			v, log, _ = strings.Cut(rest, " ")
			r.wall[j] = testcheck.Must(time.ParseDuration(v))(t)
			if r.wall[j] <= 0 || r.wall[j] > r.Render {
				t.Fatal("invalid stage timing")
			}
		}
	}
	// The card monitor samples more slowly than a warm encoder. Account
	// for all samples inside the request without inventing sub-stage peaks.
	for line := range strings.Lines(read("vram")) {
		parts := strings.SplitN(line, ", ", 3)
		if len(parts) != 3 {
			t.Fatal("invalid sample")
		}
		at := testcheck.Must(time.ParseInLocation("2006/01/02 15:04:05.000", parts[0], out[0].Started.Location()))(t)
		for i := range out {
			r := &out[i]
			if delta := at.Sub(r.Started); delta >= 0 && delta < r.Render {
				r.peak = max(r.peak, testcheck.Must(strconv.Atoi(parts[1]))(t))
			}
		}
	}
	for i, r := range out {
		if r.peak == 0 || len(r.Request) == 0 {
			t.Fatal("incomplete stage capture")
		}
		pct := func(j int) float64 { return 100 * float64(r.wall[j]) / float64(r.Render) }
		t.Logf("%s seed %d peak %d MiB, encode/denoise/decode %v (%.2f%%, %.2f%%, %.2f%% of %v)", dir, i+42, r.peak, r.wall, pct(0), pct(1), pct(2), r.Render)
	}
	return out
}
