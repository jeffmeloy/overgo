//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"image"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// The HTTP clock runs from POST to decoded PNG bytes. Model loading is lazy and included in the first request, and
// no files were evicted, so a first result is from a ready server whose files the page cache held, not a cold file
// load. Startup ends at readiness and each side reads it by a clock of its own, from before the container's start on
// sd-server's and inside a running test process on Overgo's (367 to 432 ms against 7 to 9): it is kept beside the
// draws as Ready and enters no comparison (SQA-993).
type httpDraws struct {
	Ready, First            time.Duration
	Warm                    [3]time.Duration
	CardMiB, HostKiB        int
	SessionLoad, TensorLoad time.Duration
	PeakMHz                 int
	PeakWatts               float64
}

func readHTTPDraws(t *testing.T, dir string, steps int) httpDraws {
	t.Helper()
	var out httpDraws
	var lastPrompt string
	// A request either keeps its prompt through all four draws or changes it at each: the second draw says which.
	var changing bool
	for i := range 4 {
		var draw struct {
			Setup   time.Duration `json:"setup_ns"`
			Render  time.Duration `json:"render_ns"`
			Warm    bool
			Request struct {
				Width, Height, Seed int
				Prompt              string
				Params              struct {
					Steps int `json:"sample_steps"`
				} `json:"sample_params"`
			}
		}
		seed := 42 + i
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, strconv.Itoa(seed)+".json"), &draw))
		r := draw.Request
		if r.Width != 1024 || r.Height != 1024 || r.Seed != seed || r.Prompt == "" || r.Params.Steps != steps || draw.Warm != (i > 0) || min(draw.Setup, draw.Render) <= 0 {
			t.Fatalf("unmatched %s request %+v", dir, draw)
		}
		if i == 1 {
			changing = r.Prompt != lastPrompt
		}
		if i > 0 && (r.Prompt != lastPrompt) != changing {
			t.Fatal("wrong prompt reuse")
		}
		lastPrompt = r.Prompt
		if i > 0 && draw.Setup != out.Ready {
			t.Fatal("startup changed during a run")
		}
		if i == 0 {
			out.Ready = draw.Setup
			out.First = draw.Render
		} else {
			out.Warm[i-1] = draw.Render
		}
	}
	slices.Sort(out.Warm[:])
	out.readResources(t, dir)
	read := func(name string) string {
		return string(testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t))
	}
	// Report what each server exposes. The native session load excludes
	// the lazy weight binds inside prepare and decode. Tensor load on the
	// comparator is the sum of its three explicitly reported loads.
	if strings.Contains(filepath.Base(dir), "reference") {
		for line := range strings.Lines(read("server.log")) {
			if _, rest, ok := strings.Cut(line, "loading tensors completed, taking "); ok {
				duration, _, _ := strings.Cut(rest, " ")
				out.TensorLoad += testcheck.Must(time.ParseDuration(duration))(t)
			}
		}
		if out.TensorLoad <= 0 {
			t.Fatal("missing reference load")
		}
	} else {
		var first struct {
			Load time.Duration `json:"load_ns"`
		}
		line, _, _ := strings.Cut(read("stages.jsonl"), "\n")
		testcheck.NoError(t, json.Unmarshal([]byte(line), &first))
		out.SessionLoad = first.Load
		if out.SessionLoad <= 0 {
			t.Fatal("missing session load")
		}
	}
	return out
}

func (out *httpDraws) readResources(t *testing.T, dir string) {
	t.Helper()
	read := func(name string) string {
		return string(testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t))
	}
	for line := range strings.Lines(read("vram")) {
		fields := strings.Split(strings.TrimSpace(line), ", ")
		if len(fields) != 5 {
			t.Fatalf("incomplete device sample %q", line)
		}
		out.CardMiB = max(out.CardMiB, testcheck.Must(strconv.Atoi(fields[1]))(t))
		out.PeakMHz = max(out.PeakMHz, testcheck.Must(strconv.Atoi(fields[3]))(t))
		out.PeakWatts = max(out.PeakWatts, testcheck.Must(strconv.ParseFloat(fields[4], 64))(t))
	}
	// The earliest Klein server run predates RSS sampling.
	if filepath.Base(dir) != "klein-reference" {
		for line := range strings.Lines(read("ram")) {
			fields := strings.Fields(line)
			if len(fields) > 1 && fields[0] == "VmHWM:" {
				out.HostKiB = max(out.HostKiB, testcheck.Must(strconv.Atoi(fields[1]))(t))
			}
		}
		if out.HostKiB == 0 {
			t.Fatal("missing process RSS")
		}
	}
	if out.CardMiB == 0 || out.PeakMHz == 0 || out.PeakWatts <= 0 {
		t.Fatal("missing device samples")
	}
}

type warmOutcome string

const (
	faster  warmOutcome = "faster"
	overlap warmOutcome = "overlapping ranges"
	slower  warmOutcome = "slower"
)

// An overlap does not establish a win. Preserve individual measures and
// the observed range, without claiming statistical equivalence.
type packedVerdict struct {
	Warm                             warmOutcome
	EarlierFirst, LowerPeak, Quality bool
}

func compareHTTP(t *testing.T, base, native, server string, steps int, quality bool) packedVerdict {
	t.Helper()
	a, b := filepath.Join(base, native), filepath.Join(base, server)
	read := func(dir, name string) []byte {
		return testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t)
	}
	if !bytes.Equal(read(a, "pin.json"), read(b, "pin.json")) {
		t.Fatal("different comparator pins")
	}
	var rms [4]float64
	for i := range 4 {
		prefix := strconv.Itoa(42 + i)
		request := func(dir string) json.RawMessage {
			var row struct{ Request json.RawMessage }
			testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, prefix+".json"), &row))
			return row.Request
		}
		if !bytes.Equal(request(a), request(b)) {
			t.Fatalf("different requests for seed %s", prefix)
		}
		imageAt := func(dir string) []byte {
			return flowPixelsAt(t, filepath.Join(dir, prefix+".png"), image.Rect(0, 0, 1024, 1024))
		}
		rms[i] = math.Sqrt(float64(flowSquaredError(imageAt(a), imageAt(b)))/(3*1024*1024)) / 255
	}
	x, y := readHTTPDraws(t, a, steps), readHTTPDraws(t, b, steps)
	if native == zLimited && x.CardMiB > 7<<10 {
		t.Fatal("Z-Image exceeded 7 GiB")
	}
	result := overlap
	if x.Warm[2] < y.Warm[0] {
		result = faster
	}
	if x.Warm[0] > y.Warm[2] {
		result = slower
	}
	t.Logf("%s %+v vs %s %+v warm %s RGB RMS %v", native, x, server, y, result, rms)
	return packedVerdict{result, x.First < y.First, x.CardMiB < y.CardMiB, quality}
}

// The quality look belongs to the held-out candidate only. Placement
// inherits the reading only after the corresponding output equality test.
func packedQuality(t *testing.T, base, model, pin string) bool {
	report := packedReport(t, base, model, pin)
	return report.MeetsMargin && report.LogProduct >= math.Log(40)
}

// packedReport is the pinned held-out comparison of one model.
func packedReport(t *testing.T, base, model, pin string) packedComparison {
	t.Helper()
	var reports []packedComparison
	path := filepath.Join(base, "heldout", "paired", model+".json")
	data := testcheck.Must(artifact.ReadContentFile(path))(t)
	if artifact.SHA256Hex(data) != pin {
		t.Fatal("held-out verdict changed")
	}
	testcheck.NoError(t, json.Unmarshal(data, &reports))
	if len(reports) != 1 || reports[0].Model != model {
		t.Fatal("wrong quality report")
	}
	return reports[0]
}

func TestFlux2Klein4BReferenceAndQualityVerdict(t *testing.T) {
	base := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http")
	quality := kleinReceipts(t, base)
	got := compareHTTP(t, base, matchedSide("klein", "native"), matchedSide("klein", "reference"), 4, quality)
	if got != (packedVerdict{faster, true, true, true}) {
		t.Fatalf("Klein reading changed %+v", got)
	}
	changed := compareHTTP(t, base, matchedSide("klein-open", "native"), matchedSide("klein-open", "reference"), 4, quality)
	if !changed.Quality || !changed.EarlierFirst || !changed.LowerPeak {
		t.Fatalf("changing prompts %+v", changed)
	}
	// d68ae03 generates a PNG using a separate process for each seed.
	// Only seed 47 was warm on both sides. Do not infer noise from it.
	wall := func(dir string) time.Duration {
		data := testcheck.Must(artifact.ReadContentFile(filepath.Join(base, dir, "qt", "47.wall")))(t)
		return testcheck.Must(time.ParseDuration(strings.TrimSpace(string(data)) + "s"))(t)
	}
	native, stock := wall("encoder-planes/klein"), wall("klein-reference-qt")
	t.Logf("Fantasi client warm %v vs %v", native, stock)
	if min(native, stock) <= 0 {
		t.Fatal("missing client timing")
	}
	holdMatchedReferences(t, base, "flux2-klein-4b")
}

// kleinReceipts holds the Klein draws to their pinned inventories and placement, and reads their held-out verdict.
func kleinReceipts(t *testing.T, base string) bool {
	t.Helper()
	checkStillFiles(t, base, "klein-http.sha256", "a5aaee5dc6466e2c2e3cb6ad0eace083c48afbcb223e2279591267bb4e411d5b")
	checkStillFiles(t, base, "spatial.sha256", "f5a7c6e7e8dafd4cd7a37890f14a82ef1b5372fd60b2d39a470c2538acb358ea")
	checkStillFiles(t, base, "klein-open.sha256", "95c59dba93e920558ae7b9200558ef389152573ab3831d40c489e1fd0f789fd5")
	checkStillFiles(t, filepath.Join(base, "encoder-planes"), "draws.sha256", encoderPlaneDraws)
	checkPlacement(t, base, "klein")
	checkStillFiles(t, base, matchedDraws+".sha256", matchedDrawsInventory)
	checkStillFiles(t, base, droppedDraws+".sha256", droppedDrawsInventory)
	for _, pair := range [][2]string{{"klein-spatial", matchedSide("klein", "native")}, {"encoder-planes/klein", matchedSide("klein-open", "native")}} {
		sameDraws(t, base, pair[0], pair[1])
	}
	return packedQuality(t, base, "klein", kleinHeldOut)
}

// zReceipts does the same for Z-Image, whose 7 GiB draws must equal the unlimited ones on both sides.
func zReceipts(t *testing.T, base string) bool {
	t.Helper()
	checkStillFiles(t, base, "z-http.sha256", "316afae29db3cf0b96cb6108e52f5557ce8c3deb36b4bfb866a3c8cebf18de20")
	checkStillFiles(t, base, "spatial.sha256", "f5a7c6e7e8dafd4cd7a37890f14a82ef1b5372fd60b2d39a470c2538acb358ea")
	checkStillFiles(t, base, "z-open.sha256", "9ea5c2a529cc736321e0c516529135dda60faa4947b21e754d5f2f7546f454a9")
	checkStillFiles(t, filepath.Join(base, "encoder-planes"), "draws.sha256", encoderPlaneDraws)
	checkStillFiles(t, filepath.Join(base, "stream-planes"), "z7h.sha256", "31155734dbbde428ca72f6b2bd265510941081b8aa5c819f04e811c72dccc678")
	checkPlacement(t, base, "z")
	checkStillFiles(t, base, matchedDraws+".sha256", matchedDrawsInventory)
	checkStillFiles(t, base, droppedDraws+".sha256", droppedDrawsInventory)
	for _, pair := range [][2]string{{"z-spatial", matchedSide("z", "native")}, {"encoder-planes/z", matchedSide("z-open", "native")},
		{matchedSide("z", "native"), zLimited}, {matchedSide("z", "reference"), matchedSide("z7", "reference")}} {
		sameDraws(t, base, pair[0], pair[1])
	}
	return packedQuality(t, base, "z", zHeldOut)
}

func checkPlacement(t *testing.T, base, model string) {
	t.Helper()
	sameDraws(t, base, model+"-open-native", filepath.Join("encoder-planes", model))
}

func sameDraws(t *testing.T, base, before, after string) {
	t.Helper()
	for i := range 4 {
		name := strconv.Itoa(42+i) + ".png"
		imageAt := func(dir string) []byte {
			return testcheck.Must(artifact.ReadContentFile(filepath.Join(base, dir, name)))(t)
		}
		if !bytes.Equal(imageAt(before), imageAt(after)) {
			t.Fatalf("%s placement changed %s", after, name)
		}
	}
}

// matchedSide is one side's draw directory of a cell of the matched set: native or reference.
func matchedSide(cell, side string) string { return filepath.Join(matchedDraws, cell, side) }

// The matched set is TestMatchedDraw's (internal/server) at the commit it is named for: five cells, both sides drawn in
// one session. Its native pictures are held equal to the earlier draws the placement and held-out receipts stand on.
const (
	matchedDraws          = "matched-ea4967506"
	matchedDrawsInventory = "817293c2babb4a5f7109157f12e90d62dc9327a7cf23ead899ddddd4391be47a"
	zLimited              = matchedDraws + "/z7/native"
	// droppedDraws holds the fixed cells' sessions from dropped files (TestMatchedDraw -matched-dropped), four a side.
	droppedDraws          = "matched-ed1c7c95f"
	droppedDrawsInventory = "3490ec541ec1d8bba799933ac7108208edfe73ae5d6ef047a71c406601d982fb"
	encoderPlaneDraws     = "7b45175f17c75a51577839da91aafd0ee2dc0965f806ec038770d06d7eb57499"
	kleinHeldOut          = "57677444c70fdc8f82e7a1dc29dcd531802739b985a88ec93be47007b625661c"
	zHeldOut              = "8f8e2ed5298e6a54e8390beef383c741471d13151d3017ec6914f952dfa6ab46"
)

// Replay only the paired requests. The open server panel includes four
// additional captions without a matching warm encoder draw. Cost losses
// remain open even when placement and the held-out quality check pass.
func TestZImageTurboReferenceParity(t *testing.T) {
	base := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http")
	quality := zReceipts(t, base)
	for _, pair := range [][2]string{{matchedSide("z", "native"), matchedSide("z", "reference")}, {zLimited, matchedSide("z7", "reference")}, {matchedSide("z-open", "native"), matchedSide("z-open", "reference")}} {
		got := compareHTTP(t, base, pair[0], pair[1], 8, quality)
		t.Logf("%s verdict %+v", pair[0], got)
		if !got.Quality || !got.LowerPeak {
			t.Fatalf("%s lost quality or peak advantage", pair[0])
		}
	}
	holdMatchedReferences(t, base, "z-image-turbo")
}
