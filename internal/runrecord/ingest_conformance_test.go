package runrecord

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// The first reader's stages under the stage receipt: ingest reads one source through the reference's record reader
// (dataset.ReadRawRecords, dataset.ReferenceSource.Read), one unit per source, and the publication publishes the
// membership of every unit's accepted records as one generation (dataset.PublishGeneration). Each stage's operation is
// the identity of what it reads: its configuration (the receipt's recipe), its input artifacts and the code revision,
// so a stage whose inputs are unchanged resolves the receipt it completed, and a changed input names another operation
// that no receipt answers. No command runs the curation stages yet (the stage runner is internal/curation's to make,
// crosswalk "stage-runtime"), so the operation key and the reuse rule live here beside their check; the runner moves
// them into production with its first stage.

// The stages' nodes and ports.
const (
	ingestNode      recipe.NodeID   = "ingest"
	publicationNode recipe.NodeID   = "publish"
	sourcePort      recipe.PortName = "source"
	codePort        recipe.PortName = "code"
	unitsPort       recipe.PortName = "units"
	recordsPort     recipe.PortName = "records"
	datasetPort     recipe.PortName = "dataset"
)

// The documents the stages read and write, under contracts of this test.
var (
	sourceContract        = artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "application/jsonl", Schema: "overgo-test/ingest-source/v1"}
	configurationContract = artifact.DocumentContract{Kind: artifact.KindRecipe, MediaType: "application/json", Schema: "overgo-test/ingest-configuration/v1"}
	unitContract          = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: "overgo-test/ingest-unit/v1"}
)

// readConfiguration is what an ingest unit owns: the reader's bounds, the source's convention and its inline marker
// set (the reader's templates). It is the unit's recipe.
type readConfiguration struct {
	Limits     dataset.RecordLimits `json:"limits"`
	Convention string               `json:"convention"`
	Inline     string               `json:"inline,omitzero"`
}

// publicationConfiguration is what the publication owns: the dataset's name.
type publicationConfiguration struct {
	Name string `json:"name"`
}

// ingestedTurn is one turn as the reader gives it: role, kind, text, and the payload's canonical JSON (a media turn's
// bytes' SHA-256, a tool call's arguments).
type ingestedTurn struct {
	Role    string `json:"role"`
	Kind    string `json:"kind"`
	Text    string `json:"text,omitzero"`
	Payload string `json:"payload,omitzero"`
}

// ingestedRecord is one accepted record at its position, with its raw digest, record id, turns in order and media in
// order.
type ingestedRecord struct {
	Position int            `json:"position"`
	Digest   string         `json:"digest"`
	ID       string         `json:"id"`
	Turns    []ingestedTurn `json:"turns"`
	Media    []string       `json:"media,omitempty"`
}

// ingestExclusion is one quarantined record: position, raw digest and reason.
type ingestExclusion struct {
	Position int    `json:"position"`
	Digest   string `json:"digest"`
	Reason   string `json:"reason"`
}

// ingestedUnit is one source's ingest output: every record read, accepted or excluded, in source order.
type ingestedUnit struct {
	Accepted []ingestedRecord  `json:"accepted"`
	Excluded []ingestExclusion `json:"excluded"`
}

// conformanceSource is one declared source: its name and bytes and how it is read.
type conformanceSource struct {
	name          string
	data          []byte
	configuration readConfiguration
}

// stageInterrupt is the event a stage is interrupted at: the unit or member it reaches, by position. It answers an
// error to stop the stage there, as a killed process stops it, with no terminal receipt.
type stageInterrupt func(node recipe.NodeID, source string, position int) error

// conformanceRun is one execution of the two stages over a store: the reads it made of each source and the members it
// wrote, the events a check counts.
type conformanceRun struct {
	store     artifact.Repository
	root      string
	code      CodeRevision
	interrupt stageInterrupt
	reads     map[string]int
	written   int
}

// conformanceResult is what one execution answers: each unit's output in declared order, the publication's dataset
// version, and the receipts that completed them.
type conformanceResult struct {
	units        []artifact.ID
	unitReceipts []artifact.ID
	dataset      artifact.ID
	publication  artifact.ID
}

// stageOperation is a stage's operation: the identity of its node, recipe, input bindings and code revision.
func stageOperation(node recipe.NodeID, configuration artifact.ID, inputs []StageBinding) (artifact.ID, error) {
	return artifact.JSONID(artifact.KindEvidence, struct {
		Node   recipe.NodeID  `json:"node"`
		Recipe artifact.ID    `json:"recipe"`
		Inputs []StageBinding `json:"inputs"`
	}{node, configuration, inputs})
}

// reusedOutputs is the reuse rule: a stage's outputs are reused only from a completed receipt of its operation (which
// names its recipe) that binds exactly its inputs and whose every output the store holds. Anything else -- no receipt, one left
// running by an interruption, one that does not say what it read -- leaves the stage to compute.
func reusedOutputs(ctx context.Context, reader artifact.Reader, operation artifact.ID, node recipe.NodeID, inputs []StageBinding) (StageReceipt, bool, error) {
	receipt, found, err := ResolveStageReceipt(ctx, reader, operation, node)
	if err != nil || !found || receipt.State != StageCompleted || !slices.EqualFunc(receipt.Inputs, inputs, sameStageBinding) {
		return receipt, false, err
	}
	port, kind := recordsPort, artifact.KindEvidence
	if node == publicationNode {
		port, kind = datasetPort, artifact.KindDataset
	}
	if len(receipt.Outputs) != 1 || receipt.Outputs[0].Port != port || len(receipt.Outputs[0].Artifacts) != 1 {
		return receipt, false, nil
	}
	id := receipt.Outputs[0].Artifacts[0]
	_, held, err := reader.Artifact(ctx, id)
	return receipt, held && id.Kind() == kind, err
}

func sameStageBinding(left, right StageBinding) bool {
	return left.Port == right.Port && slices.Equal(left.Artifacts, right.Artifacts)
}

// runStage runs one stage under its operation: reused when the store answers it, else admitted, run and completed. An
// interruption leaves the stage running, as a killed process does; the next run opens the next attempt.
func (run *conformanceRun) runStage(ctx context.Context, node recipe.NodeID, configuration artifact.Content, inputs []StageBinding, contents []artifact.Content, execute func() ([]StageBinding, []artifact.Content, error)) (StageReceipt, error) {
	operation, err := stageOperation(node, configuration.Descriptor.ID, inputs)
	if err != nil {
		return StageReceipt{}, err
	}
	previous, reused, err := reusedOutputs(ctx, run.store, operation, node, inputs)
	if err != nil || reused {
		return previous, err
	}
	base := StageReceipt{Version: artifact.InitialDocumentVersion, Recipe: configuration.Descriptor.ID, Node: node, Operation: operation, Attempt: previous.Attempt + 1, Inputs: inputs}
	admitted := base
	admitted.State = StageAdmitted
	code, err := codeRevisionCodec().Content(run.code)
	if err != nil {
		return StageReceipt{}, err
	}
	facts := append(slices.Clone(contents), configuration, code)
	if _, err := PublishStageReceipt(ctx, run.store, admitted, facts, []artifact.Descriptor{{ID: operation}}); err != nil {
		return StageReceipt{}, err
	}
	running := base
	running.State = StageRunning
	if _, err := PublishStageReceipt(ctx, run.store, running, nil, nil); err != nil {
		return StageReceipt{}, err
	}
	outputs, produced, err := execute()
	if err != nil {
		return StageReceipt{}, err
	}
	completed := base
	completed.State, completed.Outputs = StageCompleted, outputs
	return PublishStageReceipt(ctx, run.store, completed, produced, nil)
}

// ingest reads one source through the reference's reader into its unit.
func (run *conformanceRun) ingest(ctx context.Context, source conformanceSource) (StageReceipt, error) {
	content, err := sourceContract.ContentBytes(source.data)
	if err != nil {
		return StageReceipt{}, err
	}
	configuration, err := configurationContent(source.configuration)
	if err != nil {
		return StageReceipt{}, err
	}
	inputs := []StageBinding{{Port: sourcePort, Artifacts: []artifact.ID{content.Descriptor.ID}}, {Port: codePort, Artifacts: []artifact.ID{run.code.ID}}}
	return run.runStage(ctx, ingestNode, configuration, inputs, []artifact.Content{content}, func() ([]StageBinding, []artifact.Content, error) {
		run.reads[source.name]++
		reader := dataset.ReferenceSource{Convention: conventionNamed(source.configuration.Convention)}
		if source.configuration.Inline == dataset.InlineHermes.Name {
			reader.Inline = &dataset.InlineHermes
		}
		var unit ingestedUnit
		err := dataset.ReadRawRecords(bytes.NewReader(source.data), source.configuration.Limits, func(raw dataset.RawRecord) error {
			if err := run.interrupt(ingestNode, source.name, raw.Position); err != nil {
				return err
			}
			record, err := reader.Read(raw)
			if quarantine, ok := errors.AsType[*dataset.RecordQuarantine](err); ok {
				unit.Excluded = append(unit.Excluded, ingestExclusion{Position: raw.Position, Digest: raw.Digest, Reason: quarantine.Reason})
				return nil
			} else if err != nil {
				return err
			}
			accepted := ingestedRecord{Position: raw.Position, Digest: raw.Digest, ID: record.ID}
			for _, turn := range record.Turns {
				accepted.Turns = append(accepted.Turns, ingestedTurn{Role: turn.Role, Kind: turn.Kind, Text: turn.Text, Payload: string(turn.Payload.Bytes())})
			}
			for _, media := range record.Media {
				accepted.Media = append(accepted.Media, media.SHA256)
			}
			unit.Accepted = append(unit.Accepted, accepted)
			return nil
		})
		if err != nil {
			return nil, nil, err
		}
		data, err := json.Marshal(unit)
		if err != nil {
			return nil, nil, err
		}
		output, err := unitContract.ContentBytes(data)
		if err != nil {
			return nil, nil, err
		}
		return []StageBinding{{Port: recordsPort, Artifacts: []artifact.ID{output.Descriptor.ID}}}, []artifact.Content{output}, nil
	})
}

// conventionNamed is the reference convention a configuration names; none reads each record by its anchor.
func conventionNamed(name string) *dataset.ReferenceConvention {
	for _, convention := range []*dataset.ReferenceConvention{&dataset.ConventionAlpaca, &dataset.ConventionOpenAIMessages, &dataset.ConventionShareGPT} {
		if convention.Name == name {
			return convention
		}
	}
	return nil
}

// publish publishes the membership of the units' accepted records: each record id once, at its first occurrence in
// declared source order, one file per member.
func (run *conformanceRun) publish(ctx context.Context, name string, units []artifact.ID) (StageReceipt, error) {
	configuration, err := configurationContent(publicationConfiguration{Name: name})
	if err != nil {
		return StageReceipt{}, err
	}
	inputs := []StageBinding{{Port: unitsPort, Artifacts: units}, {Port: codePort, Artifacts: []artifact.ID{run.code.ID}}}
	return run.runStage(ctx, publicationNode, configuration, inputs, nil, func() ([]StageBinding, []artifact.Content, error) {
		var members []ingestedRecord
		seen := map[string]bool{}
		for _, id := range units {
			content, found, err := artifact.ReadContent(ctx, run.store, id)
			if err != nil || !found {
				return nil, nil, errors.Join(err, fmt.Errorf("unit %s is not held", id))
			}
			var unit ingestedUnit
			if err := json.Unmarshal(content.Data, &unit); err != nil {
				return nil, nil, err
			}
			for _, record := range unit.Accepted {
				if !seen[record.ID] {
					seen[record.ID] = true
					members = append(members, record)
				}
			}
		}
		registered, err := dataset.PublishGeneration(ctx, run.store, name, run.root, dataset.ModalityStructured, func(stage string) error {
			for index, member := range members {
				if err := run.interrupt(publicationNode, name, index); err != nil {
					return err
				}
				run.written++
				data, err := json.Marshal(member.Turns)
				if err := errors.Join(err, os.WriteFile(filepath.Join(stage, fmt.Sprintf("%06d.json", index)), data, 0o644)); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			return nil, nil, err
		}
		return []StageBinding{{Port: datasetPort, Artifacts: []artifact.ID{registered.Dataset}}}, nil, nil
	})
}

// execute runs ingest over every source, in the order given, then the publication over their units in declared order.
func (run *conformanceRun) execute(ctx context.Context, sources []conformanceSource, order []int) (conformanceResult, error) {
	run.reads, run.written = map[string]int{}, 0
	result := conformanceResult{units: make([]artifact.ID, len(sources)), unitReceipts: make([]artifact.ID, len(sources))}
	for _, index := range order {
		receipt, err := run.ingest(ctx, sources[index])
		if err != nil {
			return result, err
		}
		result.units[index], result.unitReceipts[index] = receipt.Outputs[0].Artifacts[0], receipt.ID
	}
	receipt, err := run.publish(ctx, "conformance", result.units)
	if err != nil {
		return result, err
	}
	result.dataset, result.publication = receipt.Outputs[0].Artifacts[0], receipt.ID
	return result, nil
}

// TestDatasetParityRequiresEveryDeclaredCapabilityAndRecording proves the stage receipt's replay and reuse on the first
// reader. Three sources -- ShareGPT with a quarantined record, a repeated record and an inline tool call; OpenAI
// messages whose turns interleave two images; an alpaca JSON array -- are ingested one unit per source and published
// as one membership. An ingest interrupted at each record of each source, and a publication interrupted at each
// member, resume to the outputs, exclusions and counts a clean rebuild in another store gives, recomputing only the
// unit interrupted and those not yet run; units completed in reverse order publish the same membership. Retrying the unchanged run reads no source, writes no member and commits nothing. Changing one
// source, its template, byte limit or the code revision at a time recomputes exactly the units
// that read it, reuses every other unit's receipt as it stands, and gives the publication another receipt and
// version, each equal to a clean rebuild of the changed inputs. Removing a source reuses the rest.
// An incomplete receipt or one for a different output cannot substitute for the recorded rows.
func TestDatasetParityRequiresEveryDeclaredCapabilityAndRecording(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	image := func(fill byte) string {
		png := append([]byte("\x89PNG\r\n\x1a\n"), bytes.Repeat([]byte{fill}, 16)...)
		return "data:image/png;base64," + base64.StdEncoding.EncodeToString(png)
	}
	lines := func(records ...string) []byte { return []byte(strings.Join(records, "\n") + "\n") }
	limits := dataset.DefaultRecordLimits
	sources := []conformanceSource{
		{name: "sharegpt", configuration: readConfiguration{Limits: limits, Convention: "sharegpt", Inline: dataset.InlineHermes.Name}, data: lines(
			`{"conversations":[{"from":"human","value":"What is 2+3?"},{"from":"gpt","value":"5"}]}`,
			`{"conversations":[{"from":"human","value":"broken"`,
			`{"conversations":[{"from":"human","value":"Weather?"},{"from":"gpt","value":"<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>"},{"from":"observation","value":"{\"celsius\":-3}"},{"from":"gpt","value":"Cold."}]}`,
			`{"conversations":[{"from":"human","value":"What is 2+3?"},{"from":"gpt","value":"5"}]}`,
		)},
		{name: "openai", configuration: readConfiguration{Limits: limits, Convention: "openai_messages"}, data: lines(
			`{"messages":[{"role":"user","content":[{"type":"text","text":"Compare"},{"type":"image_url","image_url":{"url":"`+image(1)+`"}},{"type":"text","text":"with"},{"type":"image_url","image_url":{"url":"`+image(2)+`"}}]},{"role":"assistant","content":"The first is darker."}]}`,
			`{"messages":[{"role":"assistant","content":"no question"}]}`,
		)},
		{name: "alpaca", configuration: readConfiguration{Limits: limits, Convention: "alpaca"}, data: []byte(
			`[{"instruction":"Name a sea","output":"Baltic"},{"instruction":"Add","input":"2 and 3","output":"5"}]`,
		)},
	}
	forward, reverse := []int{0, 1, 2}, []int{2, 1, 0}
	code := testcheck.Must(NewCodeRevision(strings.Repeat("a", 40)))(t)
	never := func(recipe.NodeID, string, int) error { return nil }
	errKilled := errors.New("killed")
	// clean is a rebuild from nothing in a store of its own.
	clean := func(sources []conformanceSource, code CodeRevision, order []int) (conformanceResult, *conformanceRun) {
		t.Helper()
		roots, store := overgodbtest.DataRoot(t)
		run := &conformanceRun{store: store, root: roots.Datasets, code: code, interrupt: never}
		return testcheck.Must(run.execute(ctx, sources, order))(t), run
	}
	reference, referenceRun := clean(sources, code, forward)
	if want := map[string]int{"sharegpt": 1, "openai": 1, "alpaca": 1}; !maps.Equal(referenceRun.reads, want) || referenceRun.written != 5 {
		t.Fatalf("a clean build read %v and wrote %d members, want each source once and 5 members", referenceRun.reads, referenceRun.written)
	}
	// What a unit holds: positions, turn order, media order, exclusions and counts.
	units := make([]ingestedUnit, len(sources))
	for index, id := range reference.units {
		held, found, err := artifact.ReadContent(ctx, referenceRun.store, id)
		if err != nil || !found {
			t.Fatalf("unit %s is not held: %v", id, err)
		}
		testcheck.NoError(t, json.Unmarshal(held.Data, &units[index]))
	}
	positions := func(unit ingestedUnit) (accepted, excluded []int) {
		for _, record := range unit.Accepted {
			accepted = append(accepted, record.Position)
		}
		for _, exclusion := range unit.Excluded {
			excluded = append(excluded, exclusion.Position)
		}
		return accepted, excluded
	}
	for index, want := range []struct{ accepted, excluded []int }{{[]int{0, 2, 3}, []int{1}}, {[]int{0}, []int{1}}, {[]int{0, 1}, nil}} {
		accepted, excluded := positions(units[index])
		if !slices.Equal(accepted, want.accepted) || !slices.Equal(excluded, want.excluded) {
			t.Fatalf("source %s accepted %v and excluded %v, want %v and %v", sources[index].name, accepted, excluded, want.accepted, want.excluded)
		}
	}
	if units[0].Accepted[0].ID != units[0].Accepted[2].ID || units[0].Excluded[0].Reason != "invalid-json" || units[1].Excluded[0].Reason == "" {
		t.Fatalf("the repeated record or the exclusions read wrong: %+v %+v", units[0], units[1].Excluded)
	}
	if kinds := turnKinds(units[0].Accepted[1]); !slices.Equal(kinds, []string{"user/text", "assistant/tool_call", "tool/tool_result", "assistant/text"}) {
		t.Fatalf("the inline tool call read as %v", kinds)
	}
	compared := units[1].Accepted[0]
	if kinds := turnKinds(compared); !slices.Equal(kinds, []string{"user/text", "user/image", "user/text", "user/image", "assistant/text"}) ||
		len(compared.Media) != 2 || compared.Media[0] == compared.Media[1] ||
		!strings.Contains(compared.Turns[1].Payload, compared.Media[0]) || !strings.Contains(compared.Turns[3].Payload, compared.Media[1]) {
		t.Fatalf("the interleaved images read as %v with media %v", kinds, compared.Media)
	}

	// Units completed in reverse order publish the same membership.
	if reversed, _ := clean(sources, code, reverse); !sameResult(reversed, reference) {
		t.Fatalf("units completed in reverse gave %+v, in order %+v", reversed, reference)
	}

	// An interruption at each record of each source, and at each member of the publication, resumes to the clean build.
	type stop struct {
		node     recipe.NodeID
		source   string
		position int
	}
	var stops []stop
	for index, source := range sources {
		for position := range len(units[index].Accepted) + len(units[index].Excluded) {
			stops = append(stops, stop{ingestNode, source.name, position})
		}
	}
	for member := range referenceRun.written {
		stops = append(stops, stop{publicationNode, "conformance", member})
	}
	for _, at := range stops {
		roots, store := overgodbtest.DataRoot(t)
		run := &conformanceRun{store: store, root: roots.Datasets, code: code, interrupt: func(node recipe.NodeID, source string, position int) error {
			if node == at.node && source == at.source && position == at.position {
				return errKilled
			}
			return nil
		}}
		if _, err := run.execute(ctx, sources, forward); !errors.Is(err, errKilled) {
			t.Fatalf("the run stopped at %+v answered %v", at, err)
		}
		run.interrupt = never
		resumed := testcheck.Must(run.execute(ctx, sources, forward))(t)
		if !slices.Equal(resumed.units, reference.units) || resumed.dataset != reference.dataset {
			t.Fatalf("resumed after %+v: units %v dataset %s, a clean build %v %s", at, resumed.units, resumed.dataset, reference.units, reference.dataset)
		}
		interrupted := slices.IndexFunc(sources, func(source conformanceSource) bool { return source.name == at.source })
		for index, source := range sources {
			want := 0
			if index == interrupted || at.node == ingestNode && index > interrupted {
				want = 1
			}
			if run.reads[source.name] != want {
				t.Fatalf("resumed after %+v: read %v, want the interrupted unit and the units after it once", at, run.reads)
			}
		}
	}

	// The unchanged run again reuses every completed artifact: no source read, no member written, nothing committed.
	head, _ := referenceRun.store.(*overgodb.Store).Head()
	again := testcheck.Must(referenceRun.execute(ctx, sources, forward))(t)
	after, _ := referenceRun.store.(*overgodb.Store).Head()
	if !sameResult(again, reference) || !slices.Equal(again.unitReceipts, reference.unitReceipts) || again.publication != reference.publication ||
		len(referenceRun.reads) != 0 || referenceRun.written != 0 || after != head {
		t.Fatalf("the unchanged run again: %+v (receipts %v), read %v, wrote %d members, head %s then %s", again, again.unitReceipts, referenceRun.reads, referenceRun.written, head, after)
	}

	// Removing a source invalidates the publication alone. Reusing the
	// remaining units must remove exactly the two unique Alpaca records.
	kept := sources[:2]
	removed := testcheck.Must(referenceRun.execute(ctx, kept, forward[:len(kept)]))(t)
	rebuilt, _ := clean(kept, code, forward[:len(kept)])
	if !sameResult(removed, rebuilt) || removed.publication != rebuilt.publication ||
		removed.dataset == reference.dataset || len(referenceRun.reads) != 0 || referenceRun.written != 3 ||
		!slices.Equal(removed.unitReceipts, reference.unitReceipts[:len(kept)]) {
		t.Fatalf("removed %s: reads %v, wrote %d members, got %v, clean %v", sources[2].name, referenceRun.reads, referenceRun.written, removed, rebuilt)
	}

	// One input changed at a time: the units that read it recompute, every other unit's receipt is reused as it stands,
	// and the publication's receipt and version change, each as a clean rebuild of the changed inputs gives them.
	changes := []struct {
		name    string
		sources []conformanceSource
		code    CodeRevision
		read    []string
		// output says the change reaches the published records; a code revision that reads them the same changes
		// every receipt and no output.
		output bool
	}{
		{"a source's bytes", with(sources, 2, func(source *conformanceSource) {
			source.data = []byte(`[{"instruction":"Name a sea","output":"North"},{"instruction":"Add","input":"2 and 3","output":"5"}]`)
		}), code, []string{"alpaca"}, true},
		{"a source's template", with(sources, 0, func(source *conformanceSource) { source.configuration.Inline = "" }), code, []string{"sharegpt"}, true},
		{"a source's byte budget", with(sources, 0, func(source *conformanceSource) {
			first, _, _ := bytes.Cut(source.data, []byte("\n"))
			source.configuration.Limits.MaxRecordBytes = int64(len(first))
		}), code, []string{"sharegpt"}, true},
		{"the code revision", sources, testcheck.Must(NewCodeRevision(strings.Repeat("b", 40)))(t), []string{"sharegpt", "openai", "alpaca"}, false},
	}
	for _, change := range changes {
		run := &conformanceRun{store: referenceRun.store, root: referenceRun.root, code: change.code, interrupt: never}
		changed := testcheck.Must(run.execute(ctx, change.sources, forward))(t)
		rebuilt, _ := clean(change.sources, change.code, forward)
		if !sameResult(changed, rebuilt) || !slices.Equal(changed.unitReceipts, rebuilt.unitReceipts) || changed.publication != rebuilt.publication ||
			changed.publication == reference.publication || run.written == 0 || (changed.dataset != reference.dataset) != change.output {
			t.Fatalf("after %s: %+v, a clean rebuild %+v; want its outputs and receipts, a new publication receipt, and a new version exactly when the records change",
				change.name, changed, rebuilt)
		}
		t.Logf("%s: read %v, reused %d of %d source receipts, published %d members", change.name, run.reads, len(sources)-len(run.reads), len(sources), run.written)
		if change.sources[0].configuration.Limits != limits {
			content, found, err := artifact.ReadContent(ctx, run.store, changed.units[0])
			if err != nil || !found {
				t.Fatalf("budgeted source missing: %v", err)
			}
			var unit ingestedUnit
			testcheck.NoError(t, json.Unmarshal(content.Data, &unit))
			if len(unit.Accepted) != 2 || len(unit.Excluded) != 2 || unit.Excluded[0] != units[0].Excluded[0] ||
				unit.Excluded[1] != (ingestExclusion{Position: 2, Digest: units[0].Accepted[1].Digest, Reason: dataset.RecordOversized}) || run.written != 4 {
				t.Fatalf("changed budget: exclusions %+v, wrote %d members", unit.Excluded, run.written)
			}
		}
		for index, source := range change.sources {
			recomputed, reads := slices.Contains(change.read, source.name), 0
			if recomputed {
				reads = 1
			}
			if run.reads[source.name] != reads ||
				recomputed == (changed.unitReceipts[index] == reference.unitReceipts[index]) {
				t.Fatalf("after %s: source %s read %d times, receipt %s (was %s); want it recomputed exactly when it read the change",
					change.name, source.name, run.reads[source.name], changed.unitReceipts[index], reference.unitReceipts[index])
			}
		}
		// Back to the unchanged inputs, everything is reused again.
		back := &conformanceRun{store: referenceRun.store, root: referenceRun.root, code: code, interrupt: never}
		if result := testcheck.Must(back.execute(ctx, sources, forward))(t); result.publication != reference.publication || len(back.reads) != 0 || back.written != 0 {
			t.Fatalf("after %s, the unchanged inputs again: %+v, read %v, wrote %d", change.name, result, back.reads, back.written)
		}
	}

	// A completed receipt is not reused when it does not say what it read (the earlier contract's, binding no inputs),
	// or when the store does not hold its output: the unit recomputes as its next attempt.
	recipeContent := testcheck.Must(configurationContent(sources[1].configuration))(t)
	inputs := []StageBinding{
		{Port: sourcePort, Artifacts: []artifact.ID{testcheck.Must(sourceContract.Identify(sources[1].data))(t)}}, {Port: codePort, Artifacts: []artifact.ID{code.ID}},
	}
	operation := testcheck.Must(stageOperation(ingestNode, recipeContent.Descriptor.ID, inputs))(t)
	unitContent, found, err := artifact.ReadContent(ctx, referenceRun.store, reference.units[1])
	if err != nil || !found {
		t.Fatalf("unit %s is not held: %v", reference.units[1], err)
	}
	unheld := testcheck.Must(unitContract.Identify([]byte(`{"accepted":[],"excluded":[]}`)))(t)
	for _, held := range []struct {
		name    string
		inputs  []StageBinding
		outputs []StageBinding
	}{
		{"binding no inputs", nil, []StageBinding{{Port: recordsPort, Artifacts: []artifact.ID{reference.units[1]}}}},
		{"whose output the store does not hold", inputs, []StageBinding{{Port: recordsPort, Artifacts: []artifact.ID{unheld}}}},
		{"with another output port", inputs, []StageBinding{{Port: datasetPort, Artifacts: []artifact.ID{reference.units[1]}}}},
		{"without a recording", inputs, nil},
		{"with only the configuration", inputs, []StageBinding{{Port: recordsPort, Artifacts: []artifact.ID{recipeContent.Descriptor.ID}}}},
		{"without recorded rows", inputs, []StageBinding{{Port: recordsPort}}},
	} {
		roots, store := overgodbtest.DataRoot(t)
		if _, err := store.Commit(ctx, artifact.Batch{Key: "test/held-receipt", Contents: []artifact.Content{recipeContent, unitContent}, Artifacts: []artifact.Descriptor{{ID: operation}}}); err != nil {
			t.Fatal(err)
		}
		earlier := earlierStageReceipt(t, store, StageReceipt{Version: artifact.InitialDocumentVersion, Recipe: recipeContent.Descriptor.ID, Node: ingestNode, Operation: operation,
			Attempt: 1, State: StageCompleted, Inputs: held.inputs, Outputs: held.outputs})
		run := &conformanceRun{store: store, root: roots.Datasets, code: code, interrupt: never}
		result := testcheck.Must(run.execute(ctx, sources, forward))(t)
		recomputed, found, err := ResolveStageReceipt(ctx, store, operation, ingestNode)
		if !sameResult(result, reference) || run.reads["openai"] != 1 || err != nil || !found || recomputed.ID != result.unitReceipts[1] ||
			recomputed.Attempt != 2 || recomputed.State != StageCompleted {
			t.Fatalf("over the completed receipt %s %s: %+v, read %v, the unit's receipt %+v (found %t, %v); want the unit recomputed as attempt 2 to the clean build",
				earlier, held.name, result, run.reads, recomputed, found, err)
		}
	}
}

// configurationContent is a stage's configuration as its recipe document.
func configurationContent(value any) (artifact.Content, error) {
	data, err := json.Marshal(value)
	if err != nil {
		return artifact.Content{}, err
	}
	return configurationContract.ContentBytes(data)
}

// sameResult says two executions gave the same unit outputs and dataset version.
func sameResult(left, right conformanceResult) bool {
	return slices.Equal(left.units, right.units) && left.dataset == right.dataset
}

// turnKinds is a record's turns as role/kind, in order.
func turnKinds(record ingestedRecord) []string {
	var kinds []string
	for _, turn := range record.Turns {
		kinds = append(kinds, turn.Role+"/"+turn.Kind)
	}
	return kinds
}

// with is the sources with one changed.
func with(sources []conformanceSource, index int, change func(*conformanceSource)) []conformanceSource {
	changed := slices.Clone(sources)
	change(&changed[index])
	return changed
}
