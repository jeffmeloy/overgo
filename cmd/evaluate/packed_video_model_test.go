//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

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
