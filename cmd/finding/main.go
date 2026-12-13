// finding records an out-of-scope observation in the typed OvergoDB finding
// register so an agent can park it without growing prompt state or drifting,
// and disposes a parked finding once it is fixed, refuted, or deferred.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/finding"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
)

func main() { clioptions.MainNamed("finding", run) }

func run() error { return runArgs(os.Args[1:], os.Stdout) }

func runArgs(args []string, output io.Writer) error {
	flags := flag.NewFlagSet("finding", flag.ContinueOnError)
	title := flags.String("title", "", "concise observation")
	severity := flags.String("severity", "", "low, medium, or high")
	closure := flags.String("closure", "", "bounded implementation path")
	check := flags.String("check", "", "command or condition that fails while the finding remains true")
	status := flags.String("status", string(finding.StatusClosed), "disposition status for -close: closed, refuted, or deferred")
	resolution := flags.String("resolution", "", "what resolved, refuted, or defers the finding (commit, owner decision, or measurement) for -close")
	cleanPath := flags.String("clean", "", "fail while this checkout path has uncommitted changes, pass once clean (cross-OS check for left-out findings)")
	var owners, evidence, closeIDs []string
	flags.Func("close", "dispose a parked finding by id: publish its closed (or -status refuted|deferred) disposition citing -resolution; repeat it to dispose every finding the one -resolution proves", func(value string) error { closeIDs = append(closeIDs, value); return nil })
	flags.Func("owner", "repeatable owner surface", func(value string) error { owners = append(owners, value); return nil })
	flags.Func("evidence", "repeatable observed evidence: free text kept as a content-addressed anchor, or an artifact id bound as itself", func(value string) error { evidence = append(evidence, value); return nil })
	command := clioptions.Command{
		Name:     "finding",
		Purpose:  "park an out-of-scope observation in the typed OvergoDB finding register, then dispose it once fixed, refuted, or deferred",
		Audience: "an agent that must record a finding without growing prompt state, and the owner who later disposes it",
		Constraints: []string{
			"create requires -title, -severity, at least one -owner and -evidence, -closure and -check",
			"disposition requires -close <finding-id>, repeatable, and -resolution, with -status closed|refuted|deferred; every finding named is checked before any disposition is published",
			"clean check (-clean <path>) opens no store, fails while path is dirty, and passes once clean",
			"help opens no store and writes no finding",
		},
	}
	if handled, err := command.ParseForHelp(flags, args, output); err != nil || handled {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("usage: finding -title <text> -severity <low|medium|high> -owner <surface> -evidence <observation> -closure <path> -check <failable-check> | finding -close <finding-id> [-close <finding-id> ...] -resolution <text> [-status closed|refuted|deferred] | finding -clean <path>")
	}
	if target := strings.TrimSpace(*cleanPath); target != "" {
		dir, err := os.Getwd()
		if err != nil {
			return err
		}
		out, err := gitauthority.Query(context.Background(), dir, "status", "--porcelain", "--", target)
		if err != nil {
			return fmt.Errorf("finding: inspect %s: %w", target, err)
		}
		if dirty := strings.TrimSpace(string(out)); dirty != "" {
			return fmt.Errorf("finding: %s still has uncommitted changes:\n%s", target, dirty)
		}
		return nil
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	var lines []string
	var batches []artifact.Batch
	if len(closeIDs) > 0 {
		lines, batches, err = dispositionBatches(ctx, store, closeIDs, finding.Status(*status), *resolution)
	} else {
		document, batch, parkErr := finding.NewTextBatch(*title, finding.Severity(*severity), owners, evidence, *closure, *check)
		lines, batches, err = []string{"FINDING parked: " + document.ID.String()}, []artifact.Batch{batch}, parkErr
	}
	if err != nil {
		return err
	}
	for index, batch := range batches {
		if _, err := store.Commit(ctx, batch); err != nil {
			return err
		}
		fmt.Fprintln(output, lines[index])
	}
	return nil
}

// dispositionBatches builds the disposition of each parked finding closeIDs names, every one checked before any is
// published, so a resolution that proves many findings disposes them in one run or none of them.
func dispositionBatches(ctx context.Context, store *overgodb.Store, closeIDs []string, status finding.Status, resolution string) ([]string, []artifact.Batch, error) {
	lines := make([]string, 0, len(closeIDs))
	batches := make([]artifact.Batch, 0, len(closeIDs))
	named := map[string]bool{}
	for _, closeID := range closeIDs {
		closeID = strings.TrimSpace(closeID)
		if named[closeID] {
			return nil, nil, fmt.Errorf("finding: -close names %s twice", closeID)
		}
		named[closeID] = true
		line, batch, err := dispositionBatch(ctx, store, closeID, status, resolution)
		if err != nil {
			return nil, nil, err
		}
		lines, batches = append(lines, line), append(batches, batch)
	}
	return lines, batches, nil
}

// dispositionBatch builds the closed, refuted, or deferred disposition of one
// parked finding; the original document stays as the observation that was
// made, and a finding takes one disposition.
func dispositionBatch(ctx context.Context, store *overgodb.Store, closeID string, status finding.Status, resolution string) (string, artifact.Batch, error) {
	var id artifact.ID
	if err := id.UnmarshalText([]byte(strings.TrimSpace(closeID))); err != nil {
		return "", artifact.Batch{}, err
	}
	content, found, err := artifact.ReadContent(ctx, store, id)
	if err != nil {
		return "", artifact.Batch{}, err
	}
	if !found {
		return "", artifact.Batch{}, errors.New("finding: the finding to dispose is not in the store")
	}
	original, err := finding.Parse(content.Data)
	if err != nil {
		return "", artifact.Batch{}, err
	}
	if _, disposed, err := finding.Disposition(ctx, store, id); err != nil {
		return "", artifact.Batch{}, err
	} else if disposed {
		return "", artifact.Batch{}, errors.New("finding: the finding already has a disposition")
	}
	document, batch, err := finding.NewDispositionBatch(ctx, store, original, status, resolution)
	if err != nil {
		return "", artifact.Batch{}, err
	}
	return fmt.Sprintf("FINDING %s: %s -> %s", status, id, document.ID), batch, nil
}
