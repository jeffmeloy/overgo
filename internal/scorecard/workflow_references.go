package scorecard

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"io/fs"
	"iter"
	"math"
	"path"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
)

// workflowReferencesJSON keeps the installed server recipes separate from measured workflow ceilings.
//
//go:embed workflow_references.json
var workflowReferencesJSON []byte

// WorkflowReference is one declared external reference for a served model and task at user size: the warm
// whole-output wall time in milliseconds and peak device memory in bytes recorded by Reference on Variant, on Machine.
// workflow_references.json lists them under "references", each with these fields:
//   - model, task and variant: the served model, its task and the workflow the reference ran;
//   - reference: what ran it, such as ComfyUI 0.46.0;
//   - machine: {host, os, arch}, the machine it was measured on, as a run's environment names one (runrecord.Machine);
//   - driver: the GPU driver's version it ran under, none where its recording names none;
//   - warm_ms and peak_card_bytes: its warm wall time and its peak device memory;
//   - cold_ms: its wall time from model files dropped from memory, their load included, none where none was recorded.
type WorkflowReference struct {
	Model     string      `json:"model"`
	Task      recipe.Task `json:"task"`
	Variant   string      `json:"variant"`
	Reference string      `json:"reference"`
	// Machine is the machine the reference was measured on. A reading is compared with it only in a record of that
	// machine (Record.Machine), since a time or a peak another machine took is no bar for this one's: the publication of
	// the Linux baseline on 2026-12-10 filed five rows comparing Linux times with ComfyUI's on Windows, whose references
	// named no machine (references-by-machine). A reference that names none is compared with nothing, and the scorecard
	// says so (Record.WorkflowReferenceNotes).
	Machine runrecord.Machine `json:"machine,omitzero"`
	// Driver is judged with Machine where it is named: a time under another driver is no bar for this one's, as a served
	// cell's is not (unjudgeable). The four Linux references of 2026-12-15 ran under 615.78.08.
	Driver string  `json:"driver,omitzero"`
	WarmMs float64 `json:"warm_ms,omitzero"`
	// ColdMs is the bar of a reading whose load started from dropped files (timeBar).
	ColdMs        float64 `json:"cold_ms,omitzero"`
	PeakCardBytes uint64  `json:"peak_card_bytes,omitzero"`
	// Matched is the reference's comparison on matched requests, in place of a warm time and a peak the record's own
	// readings are held to (MatchedComparison).
	Matched *MatchedComparison `json:"matched,omitzero"`
}

// timeBar is the reference's time a reading of cell's load start is judged against, zero where none is: a reading from
// dropped files is judged against the reference's own cold time, never its warm one, which holds no load. The scorecard
// had filed four Wan gaps of 7 to 13% so, where our warm runs matched or beat ComfyUI's on three of the four. A reading
// whose start nobody recorded is judged against the warm time, as before starts were recorded.
func (ref WorkflowReference) timeBar(cell Cell) float64 {
	switch cell.Start {
	case runrecord.LoadStartDropped:
		return ref.ColdMs
	case "":
		return ref.WarmMs
	}
	return 0
}

// workflowReferenceKeyPrefix begins the key of a gap filed when a user-size
// workflow exceeds its external reference ceiling.
const workflowReferenceKeyPrefix = gapKeyPrefix + "-reference-"

const bytesPerGiB = 1024 * 1024 * 1024

func (ref WorkflowReference) key(metricName string) string {
	sum := sha256.Sum256(fmt.Appendf(nil, "%s|%s|%s|%s", ref.Model, ref.Task, ref.Variant, metricName))
	return workflowReferenceKeyPrefix + hex.EncodeToString(sum[:])[:regressionDigits]
}

// standsOn says the reference is compared with record's readings: both name a machine, and the same, and the driver the
// reference names is the one the record was read under, where the record names one. Each reading is asked for its own
// driver besides (judges).
func (ref WorkflowReference) standsOn(record Record) bool {
	return record.Machine != (runrecord.Machine{}) && ref.Machine == record.Machine &&
		(ref.Driver == "" || record.MachineIdentity == "" || slices.Contains(strings.Fields(record.MachineIdentity), ref.Driver))
}

// judges says the reference is a bar for the reading cell: a reference that names its driver judges only a reading taken
// under it. A record's own driver had stood for its readings', and a stored reading of the driver before would have
// closed a gap against a reference of this one (SQA-933).
func (ref WorkflowReference) judges(cell Cell) bool {
	return cell.Measured() && (ref.Driver == "" || slices.Contains(strings.Fields(cell.Driver), ref.Driver))
}

// The three installed recipes share an engine but have different inputs
// and launch arguments. They supply identities, never measured ceilings.
type serverReference struct {
	Image, Driver, Kernel string
	Commit                string `json:"sdcpp_commit"`
	ImageCUDA             string `json:"image_cuda"`
	HostCUDA              string `json:"host_cuda"`
	Recipes               map[string]serverRecipe
}

type serverRecipe struct {
	Fileset     string
	Argv        []string
	OffloadArgs []string `json:"offload_args"`
	Weights     map[string]struct {
		Repo, Revision, Path, SHA256 string
		Size                         uint64
	}
}

func (r serverReference) validate() error {
	image, digest, _ := strings.Cut(r.Image, "@sha256:")
	if image == "" || !artifact.ValidHexDigest(digest) || !gitauthority.ValidObjectID(r.Commit) ||
		strings.TrimSpace(r.Driver) == "" || strings.TrimSpace(r.Kernel) == "" || strings.TrimSpace(r.HostCUDA) == "" || strings.TrimSpace(r.ImageCUDA) == "" || len(r.Recipes) != 3 {
		return fmt.Errorf("scorecard: incomplete sd-server build, environment or recipe set")
	}
	for name, s := range r.Recipes {
		args := []string{"sd-server", "--listen-ip", "0.0.0.0", "--listen-port", "1234"}
		var entries []string
		for _, input := range []struct{ role, flag string }{
			{"model", "--diffusion-model"}, {"text_encoder", "--llm"}, {"vae", "--vae"}, {"audio_vae", "--audio-vae"}, {"lora", "--lora-model-dir"},
		} {
			if input.role == "audio_vae" && name != "minimax-h3-sdcpp-cuda-x86" {
				break
			}
			w := s.Weights[input.role]
			if strings.TrimSpace(w.Repo) == "" || !gitauthority.ValidObjectID(w.Revision) || !fs.ValidPath(w.Path) || w.Path == "." || w.Size == 0 || !artifact.ValidHexDigest(w.SHA256) {
				return fmt.Errorf("scorecard: incomplete %s weight %s", name, input.role)
			}
			// Omarchy names the set by sorted destination and content digest.
			entries = append(entries, w.Path+"\x00"+w.SHA256+"\n")
			file := "/models/" + w.Path
			if input.role == "lora" {
				file = path.Dir(file)
			}
			args = append(args, input.flag, file)
		}
		slices.Sort(entries)
		if len(entries) != len(s.Weights) || s.Fileset != artifact.SHA256Hex([]byte(strings.Join(entries, "")))[:16] {
			return fmt.Errorf("scorecard: %s files differ from the installed set", name)
		}
		args = append(args, "--cfg-scale", "1.0", "--steps")
		var offload []string
		switch name {
		case "flux2-klein-4b-sdcpp-cuda-x86":
			args = append(args, "4", "--sampling-method", "euler")
		case "z-image-turbo-sdcpp-cuda-x86":
			args = append(args, "8")
			offload = []string{"--offload-to-cpu"}
		case "minimax-h3-sdcpp-cuda-x86":
			args = append(args, "4", "--flash-attn", "on", "--vae-tiling")
		default:
			return fmt.Errorf("scorecard: unknown server recipe %s", name)
		}
		if !slices.Equal(s.Argv, args) || !slices.Equal(s.OffloadArgs, offload) {
			return fmt.Errorf("scorecard: server arguments differ for %s", name)
		}
	}
	return nil
}

// parseWorkflowReferences reads and validates a workflow references document: each reference complete, a machine it
// names named whole, and one reference of a model and task on each machine under each driver.
func parseWorkflowReferences(data []byte) ([]WorkflowReference, error) {
	var document struct {
		References []WorkflowReference `json:"references"`
		Server     *serverReference    `json:"server"`
	}
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return nil, fmt.Errorf("scorecard: workflow references: %w", err)
	}
	if document.Server != nil {
		if err := document.Server.validate(); err != nil {
			return nil, err
		}
	}
	type slot struct {
		model   string
		task    recipe.Task
		machine runrecord.Machine
		driver  string
		// request tells a model's matched comparisons apart: each is of its own request.
		request string
	}
	blank := func(text string) bool { return strings.TrimSpace(text) == "" }
	seen := map[slot]bool{}
	for _, ref := range document.References {
		at := slot{ref.Model, ref.Task, ref.Machine, ref.Driver, ""}
		partial := ref.Machine != (runrecord.Machine{}) && (blank(ref.Machine.Host) || blank(ref.Machine.OS) || blank(ref.Machine.Arch))
		unbarred := !(ref.WarmMs > 0) || math.IsInf(ref.WarmMs, 0) || !(ref.ColdMs >= 0) || math.IsInf(ref.ColdMs, 0) || ref.PeakCardBytes == 0
		if ref.Matched != nil {
			// A matched comparison brings its own samples and no bar for the record's readings.
			at.request, unbarred = ref.Variant, ref.WarmMs != 0 || ref.ColdMs != 0 || ref.PeakCardBytes != 0 || ref.Machine == (runrecord.Machine{})
			if err := ref.Matched.validate(ref, document.Server); err != nil {
				return nil, err
			}
		}
		if blank(ref.Model) || !ref.Task.Valid() || blank(ref.Variant) || blank(ref.Reference) || partial || unbarred || seen[at] {
			return nil, fmt.Errorf("scorecard: workflow reference for %q %s is repeated or incomplete", ref.Model, ref.Task)
		}
		seen[at] = true
	}
	return document.References, nil
}

// declaredWorkflowReferences are the external workflow references Gaps reads.
var declaredWorkflowReferences = sync.OnceValue(func() []WorkflowReference {
	refs, err := parseWorkflowReferences(workflowReferencesJSON)
	if err != nil {
		panic(err)
	}
	return refs
})

// workflowReferenceGaps files one gap per user-size wall time or peak device memory cell that exceeds the declared
// external reference ceiling standing on the record's machine; a reference of another machine, or one of a record or
// a reference that names none, files nothing (workflowReferenceNotes says so).
func (record Record) workflowReferenceGaps(references []WorkflowReference) []Gap {
	var gaps []Gap
	for _, ref := range references {
		if !ref.standsOn(record) {
			continue
		}
		if ref.Matched != nil {
			gaps = append(gaps, ref.matchedGaps()...)
			continue
		}
		for _, row := range record.Rows {
			if row.Name != ref.Model || row.Task != ref.Task {
				continue
			}
			for _, cell := range row.Warm {
				if !ref.judges(cell) {
					continue
				}
				switch cell.Contract.Metric {
				case userSizeTimeMetric:
					if bar := ref.timeBar(cell); bar > 0 && worse(runrecord.DirectionMinimize, cell.Value, bar, 0) {
						gaps = append(gaps, Gap{
							Key:    ref.key(userSizeTimeMetric),
							Kind:   metric.Reference,
							Target: bar,
							Title:  fmt.Sprintf("Match %s wall time on %s (%.1fs vs %.1fs)", ref.Reference, ref.Model, cell.Value/1000, bar/1000),
							Detail: fmt.Sprintf("- %s %s (%s): %.1f ms exceeds %s reference %.1f ms (%.2fx) on %s\n",
								ref.Model, userSizeTimeMetric, ref.Variant, cell.Value, ref.Reference, bar, cell.Value/bar, ref.Machine),
						})
					}
				case userSizeMemoryMetric:
					limit := float64(ref.PeakCardBytes)
					if worse(runrecord.DirectionMinimize, cell.Value, limit, 0) {
						gaps = append(gaps, Gap{
							Key:    ref.key(userSizeMemoryMetric),
							Kind:   metric.Reference,
							Target: limit,
							Title:  fmt.Sprintf("Match %s peak memory on %s (%.2f GiB vs %.2f GiB)", ref.Reference, ref.Model, cell.Value/bytesPerGiB, limit/bytesPerGiB),
							Detail: fmt.Sprintf("- %s %s (%s): %.2f GiB exceeds %s reference %.2f GiB (%.2fx) on %s\n",
								ref.Model, userSizeMemoryMetric, ref.Variant, cell.Value/bytesPerGiB, ref.Reference, limit/bytesPerGiB, cell.Value/limit, ref.Machine),
						})
					}
				}
			}
		}
	}
	return gaps
}

// WorkflowReferenceNotes is the scorecard's note of each declared workflow reference none of the record's readings is
// compared with (workflowReferenceNotes), empty when each model and task with a reference has one on its machine. A
// reference measured on its own matched requests is noted where it stands, with what is frozen against it and what is
// still owed (matchedNote).
func (record Record) WorkflowReferenceNotes() string {
	return record.workflowReferenceNotes(declaredWorkflowReferences())
}

// workflowReferenceNotes says, of each model and task the references hold none of which stands on the record's
// machine, that no reference stands there, so none of its readings is compared with one, and where each was measured:
// on another machine, or on none it names. A record that names no machine has no reference standing on it.
func (record Record) workflowReferenceNotes(references []WorkflowReference) string {
	here := "the machine this record does not name"
	if record.Machine != (runrecord.Machine{}) {
		here = record.Machine.String()
	}
	var lines strings.Builder
	for _, ref := range references {
		if slices.ContainsFunc(references, func(other WorkflowReference) bool {
			return other.Model == ref.Model && other.Task == ref.Task && other.standsOn(record)
		}) {
			continue
		}
		fmt.Fprintf(&lines, "- %s %s: no reference stands on %s, so none of its readings is compared with one; %s's (%s) %s.\n",
			ref.Model, ref.Task, here, ref.Reference, ref.Variant, ref.measuredOn())
	}
	for _, ref := range references {
		if ref.Matched != nil {
			if ref.standsOn(record) {
				lines.WriteString(ref.matchedNote())
			}
			continue
		}
		if ref.Driver != "" && ref.standsOn(record) && record.readAtUserSize(ref) && !slices.ContainsFunc(slices.Collect(record.workflowReadings(ref)), Cell.AtUserSize) {
			fmt.Fprintf(&lines, "- %s %s: none of its readings was taken under driver %s, so none is compared with %s's (%s).\n",
				ref.Model, ref.Task, ref.Driver, ref.Reference, ref.Variant)
		}
	}
	if lines.Len() == 0 {
		return ""
	}
	return "\nWorkflow references:\n" + lines.String()
}

// readAtUserSize says the record holds a reading of the reference's model and task at a person's size, under any driver.
func (record Record) readAtUserSize(ref WorkflowReference) bool {
	return slices.ContainsFunc(record.Rows, func(row Row) bool {
		return row.Name == ref.Model && row.Task == ref.Task && row.Stale == "" &&
			slices.ContainsFunc(row.Warm, func(cell Cell) bool { return cell.AtUserSize() && cell.Measured() })
	})
}

// measuredOn says where the reference was measured: on the machine it names, or on none it names.
func (ref WorkflowReference) measuredOn() string {
	if ref.Machine == (runrecord.Machine{}) {
		return "names no machine it was measured on"
	}
	if ref.Driver != "" {
		return "was measured on " + ref.Machine.String() + " under driver " + ref.Driver
	}
	return "was measured on " + ref.Machine.String()
}

// workflowReadings yields the live measurements displayed beside a local reference.
func (record Record) workflowReadings(ref WorkflowReference) iter.Seq[Cell] {
	return func(yield func(Cell) bool) {
		if !ref.standsOn(record) {
			return
		}
		for _, row := range record.Rows {
			if row.Name != ref.Model || row.Task != ref.Task || row.Stale != "" {
				continue
			}
			for _, cell := range row.Warm {
				if cell.AtUserSize() && ref.judges(cell) && !yield(cell) {
					return
				}
			}
		}
	}
}

// WorkflowKey identifies a workflow ceiling, distinct from a filed decline.
func WorkflowKey(key string) bool { return strings.HasPrefix(key, workflowReferenceKeyPrefix) }

// workflowRequest identifies the requested measurement even where there
// is no comparable external recording for the current driver.
func (record Record) workflowRequest(key string) (Row, string) {
	for _, ref := range declaredWorkflowReferences() {
		for _, name := range []string{userSizeTimeMetric, userSizeMemoryMetric} {
			if ref.key(name) != key {
				continue
			}
			for _, row := range record.Rows {
				if row.Name == ref.Model && row.Task == ref.Task {
					return row, name
				}
			}
		}
	}
	return Row{}, ""
}

// workflowValue reads time and memory from the same user-size attempts.
func (record Record) workflowValue(key string) (Answer, error) {
	row, name := record.workflowRequest(key)
	var timing, value Cell
	for _, c := range row.Warm {
		if !servingReading(c) || c.unnamedMedian() || c.Carried || c.CodeCommit == "" || c.Contract.Scope != row.Recipe || c.Value <= 0 {
			continue
		}
		if c.Contract.Metric == userSizeTimeMetric {
			timing = c
		}
		if c.Contract.Metric == name {
			value = c
		}
	}
	if row.Stale != "" || row.Unchosen || !value.Source.Valid() || timing.Start == "" ||
		!slices.Equal(timing.runAttempts(), value.runAttempts()) {
		return Answer{}, fmt.Errorf("%s: missing current user-size reading for %s from a known load start", key, name)
	}
	return Answer{row, warmColumn(value), value}, nil
}

// AcceptedWorkflow checks a level accepted by the lead against the pinned
// publication and the current request. It grants no external parity.
func (record Record) AcceptedWorkflow(baseline Record, key, environment string, pin float64) (Answer, error) {
	before, err := baseline.workflowValue(key)
	if err != nil {
		return Answer{}, err
	}
	after, err := record.workflowValue(key)
	if err != nil {
		return Answer{}, err
	}
	then, now := before.Cell, after.Cell
	if baseline.Machine != record.Machine || before.Row.Model != after.Row.Model ||
		!then.Environment.Valid() || then.Environment.String() != environment || then.Value != pin ||
		then.CodeCommit != baseline.Commit || then.Driver == "" || then.Driver != now.Driver ||
		then.Contract != now.Contract || then.Unit != now.Unit || then.Policy != now.Policy {
		return Answer{}, fmt.Errorf("%s: the accepted value, environment and workflow must match %s", key, baseline.Name)
	}
	if _, why := unjudgeable(after.Column, then, now); why != "" {
		return Answer{}, fmt.Errorf("%s: %s", key, why)
	}
	// Timing noise belongs to the pinned run alone. No later sample can
	// widen it. The accepted peak in bytes remains an exact ceiling.
	var variation float64
	if n := then.RunRepeats; after.Column == metric.FirstOutput && n > 1 && n <= len(then.Repeats) {
		variation = ReadingAllowance(then.Repeats[:n])
	}
	if now.Value > pin+variation {
		return Answer{}, fmt.Errorf("%s: %s %g %s exceeds the accepted %g %s (prior variation %g)", key, after.Row.Name, now.Value, now.Unit, pin, then.Unit, variation)
	}
	return after, nil
}

// JudgesReference requires a local reference and a reading of the exact metric it has a bar for before absence from Gaps
// can close a workflow gap: a cold time no cold reference judges closes none. Time and peak memory have separate keys
// even when measured in the same run.
func (record Record) JudgesReference(key string) error {
	if !WorkflowKey(key) {
		return nil
	}
	var keyed []WorkflowReference
	for _, ref := range declaredWorkflowReferences() {
		if ref.Matched != nil {
			// A matched comparison is judged by its own samples wherever it stands.
			if slices.ContainsFunc(ref.Matched.Measures, func(m MatchedMeasure) bool { return ref.key(m.Label()) == key }) {
				if ref.standsOn(record) {
					return nil
				}
				keyed = append(keyed, ref)
			}
			continue
		}
		var name string
		switch key {
		case ref.key(userSizeTimeMetric):
			name = userSizeTimeMetric
		case ref.key(userSizeMemoryMetric):
			name = userSizeMemoryMetric
		default:
			continue
		}
		keyed = append(keyed, ref)
		for cell := range record.workflowReadings(ref) {
			if cell.Contract.Metric == name && (name != userSizeTimeMetric || ref.timeBar(cell) > 0) {
				return nil
			}
		}
		if ref.standsOn(record) {
			return fmt.Errorf("%s is not judged here: no measured %s for %s (%s) on %s under its driver whose load started as one of its times did", key, name, ref.Model, ref.Variant, record.Machine)
		}
	}
	if len(keyed) == 0 {
		return fmt.Errorf("%s names no declared workflow reference", key)
	}
	return fmt.Errorf("%s is not judged here:\n%s", key, record.workflowReferenceNotes(keyed))
}

// WorkflowParityTable renders a Markdown comparison table between each declared external workflow reference
// (workflow_references.json, such as ComfyUI 0.46.0 on the four official Wan 2.1 1.3B workflows), with the machine it
// was measured on, and this record's measured warm user-size wall time and peak device memory where the reference
// stands on the record's machine; beneath it, the note of each the record's readings are compared with none of
// (workflowReferenceNotes).
func (record Record) WorkflowParityTable() string {
	var lines strings.Builder
	// A matched comparison has no bar for the record's readings. The scorecard's notes show it (WorkflowReferenceNotes).
	barred := slices.DeleteFunc(slices.Clone(declaredWorkflowReferences()), func(ref WorkflowReference) bool { return ref.Matched != nil })
	for _, ref := range barred {
		warmTime, warmMem, measuredOn := unreadSpeed, unreadSpeed, unreadSpeed
		if ref.Machine != (runrecord.Machine{}) {
			measuredOn = strings.TrimPrefix(ref.measuredOn(), "was measured on ")
		}
		for cell := range record.workflowReadings(ref) {
			switch cell.Contract.Metric {
			case userSizeTimeMetric:
				warmTime = fmt.Sprintf("%.1f s", cell.Value/1000)
				if cell.Start != "" {
					warmTime += " from " + string(cell.Start) + " files"
				}
				if bar := ref.timeBar(cell); bar > 0 {
					warmTime += fmt.Sprintf(" (%.2fx)", cell.Value/bar)
				}
			case userSizeMemoryMetric:
				limit := float64(ref.PeakCardBytes)
				warmMem = fmt.Sprintf("%.1f GiB (%.2fx)", cell.Value/bytesPerGiB, cell.Value/limit)
			}
		}
		referenceTime := fmt.Sprintf("%.1f s", ref.WarmMs/1000)
		if ref.ColdMs > 0 {
			referenceTime += fmt.Sprintf(", %.1f s from dropped files", ref.ColdMs/1000)
		}
		fmt.Fprintf(&lines, "| %s | `%s` | %s | %s | %s | %s | %s | %.1f GiB |\n",
			ref.Model, ref.Variant, ref.Reference, measuredOn, warmTime, referenceTime, warmMem, float64(ref.PeakCardBytes)/bytesPerGiB)
	}
	if lines.Len() == 0 {
		return ""
	}
	return "| Model | Workflow | Reference | Measured on | Overgo time | Reference warm time | Overgo peak memory | Reference peak memory |\n" +
		"| --- | --- | --- | --- | --- | --- | --- | --- |\n" + lines.String() + record.workflowReferenceNotes(barred)
}
