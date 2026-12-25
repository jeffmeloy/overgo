//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

var updateMatched = flag.Bool("update-matched", false, "rewrite the scorecard's matched comparisons from the draws the data root holds")

// matchedDocument is the scorecard's reference document the matched comparisons are kept in.
const matchedDocument = "internal/scorecard/workflow_references.json"

// matchedCell is one request both servers drew: the native draws, the reference binary's, and what else the request
// was measured by.
type matchedCell struct {
	model, variant, native, server string
	steps                          int
	// heldOut and pin name the held-out comparison its quality is read from.
	heldOut, pin string
	// saved names the two client runs that timed a save of the request, where any did.
	saved [2]string
	// dropped says the cell's first picture is also read from dropped files, in droppedDraws.
	dropped bool
	// accepted answers for a debt a measure of the cell keeps, by the measure's label: the debt as the scorecard
	// words it, typed here and not read from the draws, so readings that come to owe something else are not answered
	// for by a refresh (scorecard.MatchedMeasure.Unanswered).
	accepted map[string]scorecard.Acceptance
}

// The reasons the cells' open debts stand on record with. The loads are bound by what carries them: the disk gives a
// first read 6 to 7 GB/s, and the card's link trained to 8 of its 16 lanes uploads 12.4 GB/s (measured 2026-12-24;
// reading the weights ahead in small blocks was the last gain, 7c8df2d08, and reading one weight ahead of the upload
// from pinned memory gained 0.06 s of a resident load).
var (
	levelFromDropped = map[string]scorecard.Acceptance{"first result from a dropped start": {Owed: "its readings overlap the reference's",
		Why: "level with sd-server; the load is bound by the disk's first read and the card's 8-lane link"}}
	firstChangedPrompt = scorecard.Acceptance{Owed: "its readings overlap the reference's",
		Why: "a session's first changed prompt uploads the encoder again, once, at the link's rate, and every later draw holds it and is level or ahead; holding it from the first draw costs each fixed-prompt session 3 to 4 GiB of card"}
	oneSave = scorecard.Acceptance{Owed: "every reading is worse than the reference's",
		Why: "one reading a side through Fantasi's client (2026-12-22, native 933d1f6a3), which says nothing either way; the server's draws of the request are its warm measure"}
)

// matchedCells are the matched draws the Klein and Z-Image verdicts already hold to their inventories, built when a
// verdict asks for them. As a table built when the package started, a new matched set's name owed every test of the
// package.
func matchedCells() []matchedCell {
	return []matchedCell{
		{model: "flux2-klein-4b", variant: "fixed-prompt-1024", native: matchedSide("klein", "native"), server: matchedSide("klein", "reference"), steps: 4, heldOut: "klein", pin: kleinHeldOut, dropped: true,
			accepted: levelFromDropped},
		{model: "flux2-klein-4b", variant: "changing-prompts-1024", native: matchedSide("klein-open", "native"), server: matchedSide("klein-open", "reference"), steps: 4, heldOut: "klein", pin: kleinHeldOut,
			saved: [2]string{"encoder-planes/klein", "klein-reference-qt"}, accepted: map[string]scorecard.Acceptance{"warm": firstChangedPrompt, "save": oneSave}},
		{model: "z-image-turbo", variant: "fixed-prompt-1024", native: matchedSide("z", "native"), server: matchedSide("z", "reference"), steps: 8, heldOut: "z", pin: zHeldOut, dropped: true,
			accepted: levelFromDropped},
		{model: "z-image-turbo", variant: "fixed-prompt-1024-offload", native: zLimited, server: matchedSide("z7", "reference"), steps: 8, heldOut: "z", pin: zHeldOut, dropped: true},
		{model: "z-image-turbo", variant: "changing-prompts-1024", native: matchedSide("z-open", "native"), server: matchedSide("z-open", "reference"), steps: 8, heldOut: "z", pin: zHeldOut,
			accepted: map[string]scorecard.Acceptance{"warm": firstChangedPrompt}},
	}
}

// holdMatchedReferences builds each of model's matched comparisons from the draws both servers made of the same
// requests and holds the scorecard's document to them, so no sample there is typed in. With -update-matched it writes
// them in place of the model's own, each measure keeping the readings it froze on (carried).
// The scorecard freezes a measure by these samples alone (scorecard.MatchedComparison). The verdict test of the
// model's draws calls it, after their inventories hold.
func holdMatchedReferences(t *testing.T, base, model string) {
	t.Helper()
	machine := testcheck.Must(runrecord.ThisMachine())(t)
	var drawn []scorecard.WorkflowReference
	for _, cell := range matchedCells() {
		if cell.model == model {
			drawn = append(drawn, cell.reference(t, base, machine))
		}
	}
	path := filepath.Join(testcheck.RepoRoot(t), matchedDocument)
	var document struct {
		References []json.RawMessage `json:"references"`
		Server     json.RawMessage   `json:"server"`
	}
	testcheck.NoError(t, jsonfile.Decode(path, &document))
	var kept, matched []json.RawMessage
	for _, raw := range document.References {
		var ref scorecard.WorkflowReference
		testcheck.NoError(t, json.Unmarshal(raw, &ref))
		if ref.Matched == nil || ref.Model != model {
			kept = append(kept, raw)
			continue
		}
		matched = append(matched, testcheck.Must(json.Marshal(ref))(t))
		// Newer draws of a request the document already holds keep the readings its measures froze on.
		for i, newer := range drawn {
			if newer.Variant == ref.Variant {
				drawn[i] = carried(newer, ref)
			}
		}
	}
	var built []json.RawMessage
	for _, ref := range drawn {
		built = append(built, testcheck.Must(json.Marshal(ref))(t))
	}
	if *updateMatched {
		document.References = append(kept, built...)
		data := testcheck.Must(json.MarshalIndent(document, "", "  "))(t)
		testcheck.NoError(t, os.WriteFile(path, append(data, '\n'), 0o644))
		return
	}
	if len(matched) != len(built) {
		t.Fatalf("the document holds %d matched comparisons of %s, the draws make %d", len(matched), model, len(built))
	}
	for i := range built {
		if !bytes.Equal(matched[i], built[i]) {
			t.Fatalf("matched comparison %d of %s is not its draws:\n%s\n%s", i, model, matched[i], built[i])
		}
	}
}

// reference is the cell's matched comparison as the scorecard keeps it.
func (c matchedCell) reference(t *testing.T, base string, machine runrecord.Machine) scorecard.WorkflowReference {
	t.Helper()
	// The pins and the four requests are the same bytes on both sides, or compareHTTP fails.
	if !compareHTTP(t, base, c.native, c.server, c.steps, packedQuality(t, base, c.heldOut, c.pin)).Quality {
		t.Fatalf("the held-out verdict no longer supports %s's quality reading", c.native)
	}
	read := func(dir, name string) []byte {
		return testcheck.Must(artifact.ReadContentFile(filepath.Join(base, dir, name)))(t)
	}
	var pin struct {
		Image   string
		Commit  string `json:"sdcpp_commit"`
		Driver  string
		Recipes map[string]struct{ Fileset string }
	}
	pinned := read(c.native, "pin.json")
	testcheck.NoError(t, json.Unmarshal(pinned, &pin))
	if len(pin.Recipes) != 1 {
		t.Fatalf("%s pins %d recipes", c.native, len(pin.Recipes))
	}
	var files string
	for name, served := range pin.Recipes {
		files = name + " fileset " + served.Fileset
	}
	var requests, outputs, jobs bytes.Buffer
	failed := map[string]float64{}
	for _, dir := range []string{c.native, c.server} {
		for i := range 4 {
			seed := strconv.Itoa(42 + i)
			var draw struct{ Request json.RawMessage }
			var job struct {
				ID, Status string
				Error      json.RawMessage
			}
			testcheck.NoError(t, json.Unmarshal(read(dir, seed+".json"), &draw))
			testcheck.NoError(t, json.Unmarshal(read(dir, seed+".job.json"), &job))
			if job.Status != "completed" || len(job.Error) > 0 && string(job.Error) != "null" {
				failed[dir]++
			}
			output := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(base, dir, seed+".png")))(t)
			outputs.WriteString(output.DigestHex())
			if dir == c.native {
				requests.Write(draw.Request)
				jobs.WriteString(job.ID)
			}
		}
	}
	digest := func(data []byte) string { return "sha256:" + artifact.SHA256Hex(data) }
	x, y := readHTTPDraws(t, filepath.Join(base, c.native), c.steps), readHTTPDraws(t, filepath.Join(base, c.server), c.steps)
	// A session yields one first result and one peak of each memory, and one reading beside one says nothing of a
	// change (SQA-994). The native side's further sessions of the same commit, kept beside the first as native-2 and
	// on, drew the same pictures: each adds its readings to the first's.
	sessions := []httpDraws{x}
	repeats := testcheck.Must(filepath.Glob(filepath.Join(base, c.native) + "-*"))(t)
	slices.Sort(repeats)
	for _, dir := range repeats {
		again := testcheck.Must(filepath.Rel(base, dir))(t)
		sameDraws(t, base, c.native, again)
		if string(read(again, "commit")) != string(read(c.native, "commit")) || !bytes.Equal(read(again, "pin.json"), pinned) {
			t.Fatalf("%s is not another session of %s", again, c.native)
		}
		session := readHTTPDraws(t, dir, c.steps)
		if c.native == zLimited && session.CardMiB > 7<<10 {
			t.Fatalf("%s exceeded 7 GiB", again)
		}
		sessions = append(sessions, session)
	}
	var firsts, warms []time.Duration
	var host, card []float64
	for _, session := range sessions {
		firsts = append(firsts, session.First)
		warms = append(warms, session.Warm[:]...)
		host, card = append(host, float64(session.HostKiB)), append(card, float64(session.CardMiB))
	}
	slices.Sort(warms)
	ms := func(times ...time.Duration) []float64 {
		var out []float64
		for _, d := range times {
			out = append(out, float64(d.Microseconds())/float64(time.Millisecond/time.Microsecond))
		}
		return out
	}
	measure := func(name, unit string, native, stock []float64) scorecard.MatchedMeasure {
		return scorecard.MatchedMeasure{Name: name, Unit: unit, Direction: runrecord.DirectionMinimize, Native: native, Reference: stock}
	}
	// A count of zero is a reading: no host memory was sampled for the earliest reference run, which leaves it owed.
	counted := func(n int) []float64 {
		if n == 0 {
			return nil
		}
		return []float64{float64(n)}
	}
	report := packedReport(t, base, c.heldOut, c.pin)
	quality := measure("quality", "held-out answers correct", []float64{float64(report.NativeCorrect)}, []float64{float64(report.ReferenceCorrect)})
	quality.Direction = runrecord.DirectionMaximize
	first := measure("first result", "ms", ms(firsts...), ms(y.First))
	first.Start = "ready"
	measures := []scorecard.MatchedMeasure{quality}
	proof := fmt.Sprintf("native commit %.12s jobs %s", strings.TrimSpace(string(read(c.native, "commit"))), digest(jobs.Bytes()))
	if c.dropped {
		// A first picture from dropped files (TestMatchedDraw -matched-dropped): neither server reads its weights before
		// its first request, so both walls run on the one client's clock from a ready server. Each session drew the
		// pictures its side keeps, on the cell's pin, and none of its files stayed resident.
		var drawn []byte
		cold := func(side, kept string) []float64 {
			dirs := testcheck.Must(filepath.Glob(filepath.Join(base, droppedDraws, filepath.Base(filepath.Dir(c.native)), side+"*")))(t)
			slices.Sort(dirs)
			var walls []time.Duration
			for _, dir := range dirs {
				session := testcheck.Must(filepath.Rel(base, dir))(t)
				sameDraws(t, base, kept, session)
				var cache runrecord.LoadCache
				testcheck.NoError(t, json.Unmarshal(read(session, "dropped.json"), &cache))
				if drawn == nil {
					drawn = read(session, "commit")
				}
				if cache.Start() != runrecord.LoadStartDropped || !bytes.Equal(read(session, "pin.json"), pinned) || !bytes.Equal(read(session, "commit"), drawn) {
					t.Fatalf("%s is not a session of %s from dropped files at the commit the others were drawn at", session, kept)
				}
				walls = append(walls, readHTTPDraws(t, dir, c.steps).First)
			}
			return ms(walls...)
		}
		load := measure("first result", "ms", cold("native", c.native), cold("reference", c.server))
		load.Start = string(runrecord.LoadStartDropped)
		measures = append(measures, load)
		proof += fmt.Sprintf(", from dropped files commit %.12s", strings.TrimSpace(string(drawn)))
	}
	measures = append(measures, first,
		measure("warm", "ms", ms(warms...), ms(y.Warm[:]...)),
		measure("host memory", "KiB", host, counted(y.HostKiB)),
		measure("card memory", "MiB", card, counted(y.CardMiB)),
		measure("failures", "failed requests", []float64{failed[c.native]}, []float64{failed[c.server]}),
	)
	if c.saved != [2]string{} {
		wall := func(dir string) []float64 {
			seconds := strings.TrimSpace(string(read(dir, filepath.Join("qt", "47.wall"))))
			return ms(testcheck.Must(time.ParseDuration(seconds + "s"))(t))
		}
		measures = append(measures, measure("save", "ms", wall(c.saved[0]), wall(c.saved[1])))
	}
	for i, m := range measures {
		if reason, ok := c.accepted[m.Label()]; ok {
			measures[i].Accepted = &reason
		}
	}
	return scorecard.WorkflowReference{
		Model: c.model, Task: recipe.TaskImageGen, Variant: c.variant, Reference: fmt.Sprintf("sd-server %.12s", pin.Commit),
		Machine: machine, Driver: pin.Driver,
		Matched: &scorecard.MatchedComparison{
			Bound: scorecard.MatchedBinding{
				Request: digest(requests.Bytes()), Model: files, Environment: digest(pinned), Binary: pin.Image, Outputs: digest(outputs.Bytes()),
				Scores: "heldout/paired/" + c.heldOut + ".json sha256:" + c.pin,
				Proof:  proof,
			},
			Measures: measures,
		},
	}
}
