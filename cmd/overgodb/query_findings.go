package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/finding"
	"overgo/internal/gitauthority"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// writeFindings prints the findings ledger, grouped by cause and the recipe a cause affects: every parked finding that
// has no disposition bound, and the gate's one live advisory finding. Older advisory documents are history the alias
// has moved past, and a disposed finding is read through its disposition, so neither is a live row. A comparable
// later success or a change to a left-out path is proposed for review. Only finding -close publishes a disposition.
func writeFindings(output io.Writer, repository string) error {
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	ctx := context.Background()
	advisory, advisoryFound, err := artifact.ResolveAlias(ctx, store, finding.GateAdvisoriesAlias)
	if err != nil {
		return err
	}
	advisories := 0
	disposed := map[finding.Status]int{}
	var deferred []string
	var live []liveFinding
	attempts := map[artifact.ID]bool{}
	leftOut := false
	err = visitDocuments(ctx, store, artifact.DocumentContract{
		Kind: artifact.KindEvidence, MediaType: finding.MediaType, Schema: finding.Schema,
	}, finding.Parse, func(_ overgodb.DocumentView, document finding.Document) error {
		if document.Status != finding.StatusOpen {
			return nil
		}
		if document.Title == finding.GateAdvisoriesTitle {
			advisories++
			if !advisoryFound || document.ID != advisory {
				return nil
			}
		} else if disposition, found, err := finding.Disposition(ctx, store, document.ID); err != nil {
			return err
		} else if found {
			disposed[disposition.Status]++
			if disposition.Status == finding.StatusDeferred {
				deferred = append(deferred, fmt.Sprintf("deferred %s severity=%s %s", document.ID, document.Severity, document.Title))
			}
			return nil
		}
		read, err := readLiveFinding(ctx, store, document)
		if err != nil {
			return err
		}
		if read.attempt.ID.Valid() {
			attempts[read.attempt.ID] = true
		}
		leftOut = leftOut || read.leftOut.Path != ""
		live = append(live, read)
		return nil
	})
	if err != nil {
		return err
	}
	cleared, err := clearingSuccesses(ctx, store, attempts)
	if err != nil {
		return err
	}
	var history trunkHistory
	if leftOut {
		if history, err = readTrunkHistory(ctx); err != nil {
			return err
		}
	}
	var causes []*findingCause
	byCause := map[string]*findingCause{}
	proposed := 0
	for _, read := range live {
		words, line, proves := read.said(cleared, history)
		cause := byCause[words]
		if cause == nil {
			cause = &findingCause{words: words}
			byCause[words] = cause
			causes = append(causes, cause)
		}
		cause.lines = append(cause.lines, line)
		if proves {
			proposed++
		}
	}
	for _, cause := range causes {
		fmt.Fprintf(output, "cause %s: %d live\n", cause.words, len(cause.lines))
		for _, line := range cause.lines {
			fmt.Fprintf(output, "  %s\n", line)
		}
	}
	for _, line := range deferred {
		fmt.Fprintln(output, line)
	}
	fmt.Fprintf(output, "%d live finding(s) in %d cause(s), %d with a proposed closure and the evidence that proves it; %d closed, %d refuted, %d deferred by disposition; %d gate advisory document(s) of which the alias target counts; audit rule: a finding is live until a disposition alias binds it, a proposed closure binds none until finding -close <id> -resolution <evidence> publishes it, a deferred finding is acknowledged debt whose disposition cites the reason, and the gate advisory is live only at its alias\n",
		len(live), len(causes), proposed, disposed[finding.StatusClosed], disposed[finding.StatusRefuted], disposed[finding.StatusDeferred], advisories)
	return nil
}

// liveFinding is a live finding and the cause it records where a check can read one: the landing that left its path
// out (finding.ReadLeftOut), or the failed serving attempt it parks, which its evidence cites.
type liveFinding struct {
	document finding.Document
	leftOut  finding.LeftOut
	attempt  runrecord.ServingObservation
}

// findingCause is the live findings that share a cause and the recipe it affects, each said as the ledger says it.
type findingCause struct {
	words string
	lines []string
}

// readLiveFinding reads the cause document records: the landing it was filed for, or the failed attempt among its
// evidence; a finding that records neither is read as its title.
func readLiveFinding(ctx context.Context, store *overgodb.Store, document finding.Document) (liveFinding, error) {
	read := liveFinding{document: document}
	leftOut, filed, err := finding.ReadLeftOut(ctx, store, document)
	if err != nil || filed {
		read.leftOut = leftOut
		return read, err
	}
	for _, id := range document.Evidence {
		content, found, err := artifact.ReadContent(ctx, store, id)
		if err != nil {
			return read, err
		}
		if !found || content.Descriptor.MediaType != runrecord.ServingObservationMediaType {
			continue
		}
		attempt, err := runrecord.ParseServingObservation(content.Data)
		if err != nil {
			return read, err
		}
		if attempt.Outcome == runrecord.OutcomeFailed {
			read.attempt = attempt
			break
		}
	}
	return read, nil
}

// said reports the cause, the evidence reviewed and whether it supports a proposal.
func (read liveFinding) said(cleared map[artifact.ID]runrecord.ServingObservation, history trunkHistory) (cause, line string, proves bool) {
	id := read.document.ID
	if attempt := read.attempt; attempt.ID.Valid() {
		cause = fmt.Sprintf("%q model=%s recipe=%s", string(attempt.Task)+" serving attempt failed: "+attempt.Failure, attempt.Model, attempt.Recipe)
		if success, found := cleared[attempt.ID]; found {
			if reason := reviewSuccess(attempt, success); reason != "" {
				return cause, fmt.Sprintf("live %s attempt=%s evidence=%s: %s", id, attempt.ID, success.ID, reason), false
			}
			return cause, fmt.Sprintf("propose closed %s attempt=%s evidence=%s: the recipe succeeded at %s after failing at %s",
				id, attempt.ID, success.ID, success.CodeCommit, attempt.CodeCommit), true
		}
		return cause, fmt.Sprintf("live %s attempt=%s: no newer success of the recipe clears it from the failure rate", id, attempt.ID), false
	}
	if leftOut := read.leftOut; leftOut.Path != "" {
		cause = fmt.Sprintf("%q", "left out when "+leftOut.Step+" landed as "+leftOut.Commit)
		changed, unproven := history.changedAfter(leftOut)
		if unproven != "" {
			return cause, fmt.Sprintf("live %s path=%s: %s", id, leftOut.Path, unproven), false
		}
		return cause, fmt.Sprintf("propose closed %s path=%s evidence=%s: the first trunk commit after the landing that changed the path", id, leftOut.Path, changed), true
	}
	return fmt.Sprintf("%q", read.document.Title), fmt.Sprintf("live %s severity=%s", id, read.document.Severity), false
}

// reviewSuccess explains why a success that meets the failure tally's Clears rule
// still needs investigation before it can support a proposal to close a finding.
func reviewSuccess(failure, success runrecord.ServingObservation) string {
	switch {
	case failure.CodeCommit == "" || success.CodeCommit == "":
		return "a serving attempt has no recorded commit"
	case success.Verification != string(modelrecipe.StateVerified):
		return "the later success lacks current verification"
	case len(failure.Lost) != 0 || len(success.Lost) != 0:
		return "a serving record is incomplete"
	case failure.Model != success.Model || failure.Task != success.Task || failure.Environment != success.Environment ||
		failure.Policy != success.Policy || failure.Compatibility != success.Compatibility || failure.RealizedResidency != success.RealizedResidency:
		return "the later success used a different serving configuration"
	case failure.UserSize != success.UserSize || failure.Preset != success.Preset || failure.SessionReused != success.SessionReused:
		return "the later success used a different request size, preset or session state"
	}
	return ""
}

// clearingSuccesses is, for each failed attempt attempts holds, the success that clears it from its recipe's failure
// rate: the recipe's newest success, where it is newer than the failure and clears it
// (runrecord.ServingObservation.Clears), read newest first as the scorecard's failure tally reads a recipe's attempts.
func clearingSuccesses(ctx context.Context, store *overgodb.Store, attempts map[artifact.ID]bool) (map[artifact.ID]runrecord.ServingObservation, error) {
	cleared := map[artifact.ID]runrecord.ServingObservation{}
	if len(attempts) == 0 {
		return cleared, nil
	}
	newest := map[artifact.ID]runrecord.ServingObservation{}
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{
			Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema,
		}},
		Order: overgodb.DocumentNewestFirst,
	}, runrecord.ParseServingObservation, func(_ overgodb.DocumentView, observation runrecord.ServingObservation) error {
		success, succeeded := newest[observation.Recipe]
		switch {
		case observation.Outcome == runrecord.OutcomeSucceeded && !succeeded:
			newest[observation.Recipe] = observation
		case observation.Outcome == runrecord.OutcomeFailed && succeeded && attempts[observation.ID] && success.Clears(observation):
			cleared[observation.ID] = success
		}
		return nil
	})
	return cleared, err
}

// trunkHistory is the trunk's first-parent history as the checkout the ledger is read in holds it, newest first: each
// landed commit, and for each path the commits that changed it. A ledger read outside a checkout has none.
type trunkHistory struct {
	read    bool
	commits []string
	changed map[string][]int
}

// readTrunkHistory reads the history of the trunk checkout of the folder the ledger is read in, in one git process.
func readTrunkHistory(ctx context.Context) (trunkHistory, error) {
	directory, err := os.Getwd()
	if err != nil {
		return trunkHistory{}, err
	}
	checkout, err := gitauthority.TrunkCheckout(ctx, directory)
	if err != nil || checkout == "" {
		return trunkHistory{}, err
	}
	log, err := gitauthority.Query(ctx, checkout, "log", "--first-parent", "--no-renames", "--name-only", "--format=%x00%H", "HEAD")
	if err != nil {
		return trunkHistory{}, err
	}
	history := trunkHistory{read: true, changed: map[string][]int{}}
	for entry := range strings.SplitSeq(string(log), "\x00") {
		commit, paths, _ := strings.Cut(entry, "\n")
		if commit == "" {
			continue
		}
		for path := range strings.SplitSeq(paths, "\n") {
			if path != "" {
				history.changed[path] = append(history.changed[path], len(history.commits))
			}
		}
		history.commits = append(history.commits, commit)
	}
	return history, nil
}

// changedAfter is the first trunk commit after the one leftOut's landing landed as that changed its path, or why the
// history proves none: a path no later commit changed was left out and never landed, and a landing the history does not
// hold, or names ambiguously, proves nothing of what followed it.
func (history trunkHistory) changedAfter(leftOut finding.LeftOut) (commit, unproven string) {
	if !history.read {
		return "", "no trunk history: the ledger was read outside a checkout"
	}
	var landed []int
	for index, commit := range history.commits {
		if strings.HasPrefix(commit, leftOut.Commit) {
			landed = append(landed, index)
		}
	}
	if len(landed) != 1 {
		return "", fmt.Sprintf("the trunk's history holds %d commits named %q", len(landed), leftOut.Commit)
	}
	changes := history.changed[leftOut.Path]
	position, _ := slices.BinarySearch(changes, landed[0])
	if position == 0 {
		return "", "no trunk commit after the landing changed the path"
	}
	return history.commits[changes[position-1]], ""
}
