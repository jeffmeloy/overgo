package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/inferencesurface"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// runRecordPaired commits the paired serving record at recordPath, measured by this checkout under the frozen protocol
// at protocolPath, to the store (benchmarkrecord.PublishPairedServing).
func runRecordPaired(ctx context.Context, protocolPath, recordPath string, out io.Writer) error {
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
	_, err = fmt.Fprintf(out, "paired serving record %s committed as %s\n", record.ID, benchmarkrecord.PairedServingAlias(record.Protocol, record.Surface))
	return err
}

// recordPaired reads the protocol at protocolPath and commits the record at recordPath to repository for a tree whose
// inference surface is surface.
func recordPaired(ctx context.Context, protocolPath, recordPath string, repository artifact.Repository, surface string) (benchmarkrecord.PairedServingRecord, error) {
	protocol, err := readPairedProtocol(protocolPath)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	data, err := os.ReadFile(recordPath)
	if err != nil {
		return benchmarkrecord.PairedServingRecord{}, err
	}
	return benchmarkrecord.PublishPairedServing(ctx, repository, protocol, data, surface)
}

// runCheckPaired judges the newest store record of the frozen protocol at path that this checkout's inference surface
// measured, for this machine, reading the store without its write lock and running nothing on a device. It prints the
// verdict and fails unless it is a pass.
func runCheckPaired(ctx context.Context, path string, out io.Writer) error {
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

// readPairedProtocol reads the frozen protocol at path.
func readPairedProtocol(path string) (benchmarkrecord.PairedServingProtocol, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return benchmarkrecord.PairedServingProtocol{}, err
	}
	return benchmarkrecord.ParsePairedServingProtocol(data)
}
