package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/decided"
	"overgo/internal/inferencesurface"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// runRecordPaired commits the paired serving record at recordPath, measured by this checkout under the frozen protocol
// at protocolPath, to the store (benchmarkrecord.PublishPairedServing), and a loss-limit protocol's control-only
// calibration into the protocol file too (recordPaired).
func runRecordPaired(ctx context.Context, protocolPath, recordPath string, out io.Writer) error {
	if _, err := readDecidedProtocol(ctx, protocolPath); err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { _ = store.Close() }()
	surface, err := inferencesurface.Digest(ctx, ".")
	if err != nil {
		return fmt.Errorf("benchmark: inference surface of the measured tree: %w", err)
	}
	record, err := recordPaired(ctx, protocolPath, recordPath, store, surface)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(out, "paired serving record %s committed as %s\n", record.ID, benchmarkrecord.PairedServingAlias(record.Protocol, record.Surface)); err != nil {
		return err
	}
	protocol, err := readPairedProtocol(protocolPath)
	if err != nil {
		return err
	}
	if protocol.Calibration.Record == record.ID {
		_, err = fmt.Fprintf(out, "recorded as the control-only calibration of %s, which now measures %d rounds a prompt\n", protocolPath, protocol.Rounds)
	}
	return err
}

// recordPaired reads the protocol at protocolPath and commits the record at recordPath to repository for a tree whose
// inference surface is surface. Where the protocol is a loss-limit protocol whose calibration is not yet recorded, the
// record is that calibration (capturePaired): it is committed under the protocol as frozen before it
// (benchmarkrecord.PairedServingProtocol.Calibrating), and recorded into the protocol at protocolPath with the rounds it
// sizes (benchmarkrecord.CalibratePairedServing), each with its source, the file written only once the protocol it
// holds reads back.
func recordPaired(ctx context.Context, protocolPath, recordPath string, repository artifact.Repository, surface string) (benchmarkrecord.PairedServingRecord, error) {
	protocol, err := readPairedProtocol(protocolPath)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	data, err := os.ReadFile(recordPath)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	if protocol.Rule.Version != benchmarkrecord.PairedServingRuleLossLimit || protocol.Calibration.Record != (artifact.ID{}) {
		return benchmarkrecord.PublishPairedServing(ctx, repository, protocol, data, surface)
	}
	record, err := benchmarkrecord.PublishPairedServing(ctx, repository, protocol.Calibrating(), data, surface)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	calibrated, err := benchmarkrecord.CalibratePairedServing(protocol, record)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	calibration := calibrated.Calibration
	calibrated.Sources = maps.Clone(protocol.Sources)
	calibrated.Sources["calibration"] = strings.TrimSpace(protocol.Sources["calibration"] + fmt.Sprintf(
		" Recorded by benchmark -record-paired from the control-only paired serving record %s, measured on %s by the tree whose inference surface is %s: the control's mean throughput at each prompt %v and the paired difference's spread within each order %v, and its mean first output %v and that spread %v (benchmarkrecord.CalibratePairedServing).",
		record.ID, record.Load.Device, record.Surface, calibration.Means, calibration.Deviations, calibration.FirstOutputMeans, calibration.FirstOutputDeviations))
	calibrated.Sources["rounds"] = fmt.Sprintf("benchmarkrecord's pairedServingRounds: the fewest rounds, as many in each order, at which each prompt's one-sided bounds at %g confidence resolve their throughput and first-output loss limits with %g power at the calibration's spreads, %d, recorded by benchmark -record-paired from %s.",
		calibrated.Confidence, calibrated.Power, calibrated.Rounds, record.ID)
	frozen, err := json.MarshalIndent(calibrated, "", "  ")
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	if _, err := benchmarkrecord.ParsePairedServingProtocol(frozen); err != nil {
		return benchmarkrecord.PairedServingRecord{}, fmt.Errorf("benchmark: the calibrated protocol does not read back: %w", err)
	}
	return record, os.WriteFile(protocolPath, append(frozen, '\n'), 0o644)
}

// runCheckPaired judges the newest store record of the frozen protocol at path that this checkout's inference surface
// measured, for this machine, reading the store without its write lock and running nothing on a device, once its
// decided numbers are the owner's recorded answers (readDecidedProtocol). It prints the verdict and fails unless it is a
// pass.
func runCheckPaired(ctx context.Context, path string, out io.Writer) error {
	if _, err := readDecidedProtocol(ctx, path); err != nil {
		return err
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { _ = store.Close() }()
	surface, err := inferencesurface.Digest(ctx, ".")
	if err != nil {
		return fmt.Errorf("benchmark: inference surface of the checked tree: %w", err)
	}
	machine, err := runrecord.ThisMachine()
	if err != nil {
		return err
	}
	verdict, err := checkPaired(ctx, path, store, surface, machine.Host)
	if err != nil {
		return err
	}
	if err := clioptions.WritePrettyJSON(out, verdict); err != nil {
		return err
	}
	if verdict.Outcome != benchmarkrecord.PairedServingPass {
		return fmt.Errorf("benchmark: paired serving is %s: %s", verdict.Outcome, strings.Join(verdict.Reasons, "; "))
	}
	return nil
}

// checkPaired reads the protocol at path and judges its newest record in store that a tree whose inference surface is
// surface measured, for that tree on the machine named host (benchmarkrecord.CheckPairedServing).
func checkPaired(ctx context.Context, path string, store artifact.Reader, surface, host string) (benchmarkrecord.PairedServingVerdict, error) {
	protocol, err := readPairedProtocol(path)
	if err != nil {
		return benchmarkrecord.PairedServingVerdict{}, err
	}
	return benchmarkrecord.CheckPairedServing(ctx, store, protocol, surface, host)
}

// runReplayPaired judges the store record recordID of the frozen protocol at path again, reading the store without its
// write lock and running nothing on a device (benchmarkrecord.ReplayPairedServing), and prints the historical and the
// current judgement. It changes nothing in the store, whatever either says.
func runReplayPaired(ctx context.Context, path, recordID string, out io.Writer) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { _ = store.Close() }()
	replay, err := replayPaired(ctx, path, recordID, store)
	if err != nil {
		return err
	}
	return clioptions.WritePrettyJSON(out, replay)
}

// replayPaired reads the protocol at path and replays the record recordID names in store
// (benchmarkrecord.ReplayPairedServing).
func replayPaired(ctx context.Context, path, recordID string, store artifact.Reader) (benchmarkrecord.PairedServingReplay, error) {
	protocol, err := readPairedProtocol(path)
	if err != nil {
		return benchmarkrecord.PairedServingReplay{}, err
	}
	id, err := artifact.ParseID(recordID)
	if err != nil {
		return benchmarkrecord.PairedServingReplay{}, fmt.Errorf("benchmark: paired serving record %q: %w", recordID, err)
	}
	return benchmarkrecord.ReplayPairedServing(ctx, store, protocol, id)
}

// readDecidedProtocol reads the frozen protocol at path, as a command that measures, commits or judges it in this
// checkout does, its decided numbers held to the owner's recorded answers (decidedNumbers).
func readDecidedProtocol(ctx context.Context, path string) (benchmarkrecord.PairedServingProtocol, error) {
	protocol, err := readPairedProtocol(path)
	if err != nil {
		return benchmarkrecord.PairedServingProtocol{}, err
	}
	return protocol, decidedNumbers(ctx, ".", protocol)
}

// citedDecision reads how source cites an owner's decided number, as internal/decided's constants do: "decided
// <decision> at <landing>", the landing a commit's hexadecimal name or the start of it.
func citedDecision(source string) (decision, landing string, cited bool) {
	_, rest, found := strings.Cut(source, "decided ")
	if !found {
		return "", "", false
	}
	decision, rest, found = strings.Cut(rest, " at ")
	if end := strings.IndexFunc(rest, func(r rune) bool { return !strings.ContainsRune("0123456789abcdef", r) }); end >= 0 {
		rest = rest[:end]
	}
	return decision, rest, found && decision != "" && !strings.ContainsFunc(decision, unicode.IsSpace) && rest != ""
}

// statedNumbers are the numbers answer states, a percentage as the fraction it is: each run of decimal digits, with a
// point and digits after it or none, and a percent sign after that or none.
func statedNumbers(answer string) ([]float64, error) {
	digit := func(r rune) bool { return r >= '0' && r <= '9' }
	other := func(r rune) bool { return !digit(r) }
	var stated []float64
	for rest := answer; ; {
		start := strings.IndexFunc(rest, digit)
		if start < 0 {
			return stated, nil
		}
		rest = rest[start:]
		end := strings.IndexFunc(rest, other)
		if end < 0 {
			end = len(rest)
		}
		if fraction, pointed := strings.CutPrefix(rest[end:], "."); pointed && strings.IndexFunc(fraction, digit) == 0 {
			if more := strings.IndexFunc(fraction, other); more < 0 {
				end = len(rest)
			} else {
				end += len(".") + more
			}
		}
		value, err := strconv.ParseFloat(rest[:end], 64)
		if err != nil {
			return nil, err
		}
		if strings.HasPrefix(rest[end:], "%") {
			value /= 100
		}
		stated, rest = append(stated, value), rest[end:]
	}
}

// decidedNumbers refuses a loss-limit protocol, in the repository at repo, whose throughput and first-output loss
// limits, confidence, power and calibration rounds are not the owner's recorded answers: each one's source cites its decision and landing
// (citedDecision), the landing is the first on the repository's first-parent history to record an answer to that
// decision (decided.AnsweringLanding), and the answer states each value, as a number or as a percentage of one. A
// protocol judged by measured rounds alone decides no such number.
func decidedNumbers(ctx context.Context, repo string, protocol benchmarkrecord.PairedServingProtocol) error {
	if protocol.Rule.Version != benchmarkrecord.PairedServingRuleLossLimit {
		return nil
	}
	var refused []string
	type decidedField struct {
		name   string
		values []float64
	}
	fields := []decidedField{
		{"losses", protocol.Losses}, {"confidence", []float64{protocol.Confidence}}, {"power", []float64{protocol.Power}},
		{"calibration", []float64{float64(protocol.Calibration.Rounds)}},
	}
	if protocol.FirstOutputLosses != nil {
		fields = append(fields, decidedField{"first_output_losses", protocol.FirstOutputLosses})
	}
	for _, field := range fields {
		decision, cited, found := citedDecision(protocol.Sources[field.name])
		if !found {
			refused = append(refused, fmt.Sprintf("the source of its %s cites no decided number (\"decided <decision> at <landing>\")", field.name))
			continue
		}
		landing, _, answer, err := decided.AnsweringLanding(ctx, repo, decision)
		if err != nil {
			refused = append(refused, fmt.Sprintf("its %s: %v", field.name, err))
			continue
		}
		if !strings.HasPrefix(landing, cited) {
			refused = append(refused, fmt.Sprintf("its %s cites decision %s at %s, not at %.12s, the landing that recorded its answer", field.name, decision, cited, landing))
			continue
		}
		stated, err := statedNumbers(answer)
		if err != nil {
			return err
		}
		for _, value := range field.values {
			if !slices.Contains(stated, value) {
				refused = append(refused, fmt.Sprintf("its %s freezes %g, which decision %s's answer at %.12s, %q, does not state", field.name, value, decision, landing, answer))
			}
		}
	}
	if len(refused) > 0 {
		return fmt.Errorf("benchmark: the paired serving protocol's decided numbers are not the owner's recorded answers: %s", strings.Join(refused, "; "))
	}
	return nil
}

// readPairedProtocol reads the frozen protocol at path.
func readPairedProtocol(path string) (benchmarkrecord.PairedServingProtocol, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return benchmarkrecord.PairedServingProtocol{}, err
	}
	return benchmarkrecord.ParsePairedServingProtocol(data)
}
