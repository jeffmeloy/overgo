package main

import (
	"context"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
)

// restorationInventory prints what the history says of each restoration target of targets, once each by its key
// (scorecard.History.Restorations): its cell and target; the key's life in the plan in the checkout at root
// (planLives), where a target the plan moved keeps the target its decline was filed with and the readings that set it;
// each reading that set a target, what the target adds to it, the conditions it was read under and the serving attempts
// it was read from, with the page-cache start each attempt's own record in store states (recordedStarts); and why the
// target is open. A start a reading did not record is recovered only where every one of its attempts' own records
// states one start: no value, date or other attempt recovers it. It reads, and grants nothing.
func restorationInventory(ctx context.Context, output io.Writer, root string, store *overgodb.Store, history scorecard.History, targets map[string]scorecard.Target) error {
	keys := slices.Sorted(maps.Keys(targets))
	lives, err := planLives(ctx, root, keys)
	if err != nil {
		return err
	}
	filed := map[string]scorecard.Target{}
	for _, key := range keys {
		if target, moved := lives[key].filedAt(targets[key]); moved {
			filed[key] = target
		}
	}
	original := map[string]scorecard.Restoration{}
	for _, restoration := range history.Restorations(filed) {
		original[restoration.Key] = restoration
	}
	inventory := history.Restorations(targets)
	fmt.Fprintf(output, "restoration inventory: %d targets, each once by its key; it grants no restoration and no cycle credit\n", len(inventory))
	for _, restoration := range inventory {
		fmt.Fprintf(output, "- %s %s %s %s %q: target %v\n  plan: %s\n", restoration.Key, restoration.Row, restoration.Task, restoration.Column, restoration.Measure,
			restoration.Target, lives[restoration.Key].say())
		sets := []scorecard.Restoration{restoration}
		if earlier, moved := original[restoration.Key]; moved {
			sets = append(sets, earlier)
		}
		for _, set := range sets {
			if len(set.Sources) == 0 {
				fmt.Fprintf(output, "  target %g: set by nothing the history holds\n", set.Target.Value)
			}
			for _, source := range set.Sources {
				recovery, err := recordedStarts(ctx, store, source)
				if err != nil {
					return fmt.Errorf("%s: %w", restoration.Key, err)
				}
				fmt.Fprintf(output, "  target %g: set by %s: %g %s, allowed %g, under %s\n    %d attempts: %s\n    %s\n", set.Target.Value, source.From, source.Value, source.Unit,
					source.Allowed, source.Conditions(), len(source.Attempts), joinIDs(source.Attempts), recovery)
			}
		}
		if restoration.Open == "" {
			fmt.Fprintf(output, "  back at its target\n")
			continue
		}
		fmt.Fprintf(output, "  open: %s\n", strings.TrimPrefix(restoration.Open, restoration.Key+" is open: "))
	}
	return nil
}

// recordedStarts says what the serving records of the attempts source was read from, as store holds them, state of the
// page-cache state each attempt's load started from (runrecord.LoadCache.Start), the one immutable evidence of it, and
// whether they recover the start of a reading whose timing includes its load: every one states one start, the start
// the reading was judged under.
func recordedStarts(ctx context.Context, store *overgodb.Store, source scorecard.RestorationSource) (string, error) {
	if !source.TimesItsLoad {
		return "a timing that excludes its load: no start to recover", nil
	}
	stated := map[runrecord.LoadStart]int{}
	for _, attempt := range source.Attempts {
		descriptor, found, err := store.Artifact(ctx, attempt)
		if err != nil {
			return "", err
		}
		if !found || descriptor.Schema != runrecord.ServingObservationSchema {
			return "", fmt.Errorf("attempt %s, which set a target, has no serving record in the store", attempt)
		}
		observation, err := runrecord.RequireServingObservation(ctx, store, attempt)
		if err != nil {
			return "", err
		}
		stated[observation.LoadCache.Start()]++
	}
	said := make([]string, 0, len(stated))
	for _, start := range slices.Sorted(maps.Keys(stated)) {
		said = append(said, fmt.Sprintf("%d %s", stated[start], statedStart(start)))
	}
	recovered := "so their records do not recover its start"
	if len(source.Attempts) > 0 && source.Start != "" && stated[source.Start] == len(source.Attempts) {
		recovered = "so their records recover its start: " + string(source.Start)
	}
	return fmt.Sprintf("their own records state: %s; %s", strings.Join(said, ", "), recovered), nil
}

// statedStart names a start an attempt's record states, none where it states no drop.
func statedStart(start runrecord.LoadStart) string {
	if start == "" {
		return "no load start"
	}
	return "a load from files " + string(start)
}

// joinIDs is the attempts by their identities, none said where there are none.
func joinIDs(ids []artifact.ID) string {
	if len(ids) == 0 {
		return "none named"
	}
	said := make([]string, len(ids))
	for index, id := range ids {
		said[index] = id.String()
	}
	return strings.Join(said, ", ")
}

// planEvent is a key's check as a revision of the plan left it: filed with a target and the filing it names (held),
// checked with none (untargeted) or left out.
type planEvent struct {
	revision         string
	target           scorecard.Target
	held, untargeted bool
}

// planLife is a key's check through the plan's revisions, one event for each revision that changed it (planLives).
type planLife []planEvent

// planLives are each key's life in the plan in the checkout at root, oldest first: each revision whose plan files the
// key's decline, moves its target, checks it with none, or leaves it out (planTargets), among the revisions of the trunk,
// its first parents, that git finds changing a line that names one of keys, a merge by what it changed of its first
// parent's plan. The plan of each is read for its checks alone, as restorationTargets reads it.
func planLives(ctx context.Context, root string, keys []string) (map[string]planLife, error) {
	lives := map[string]planLife{}
	if len(keys) == 0 {
		return lives, nil
	}
	listed, err := gitauthority.Query(ctx, root, "log", "--first-parent", "--reverse", "--format=%H", "-E", "-G", strings.Join(keys, "|"), "--", plan.Path)
	if err != nil {
		return nil, err
	}
	for revision := range strings.FieldsSeq(string(listed)) {
		data, err := gitauthority.Query(ctx, root, "show", revision+":"+plan.Path)
		if err != nil {
			return nil, err
		}
		filed, untargeted, err := planTargets(data)
		if err != nil {
			return nil, fmt.Errorf("%.12s:%s: %w", revision, plan.Path, err)
		}
		for _, key := range keys {
			event := planEvent{revision: revision, target: filed[key], untargeted: slices.Contains(untargeted, key)}
			_, event.held = filed[key]
			life := lives[key]
			last := len(life) - 1
			if last < 0 && !event.held && !event.untargeted || last >= 0 && life[last].held == event.held && life[last].untargeted == event.untargeted && life[last].target == event.target {
				continue
			}
			lives[key] = append(life, event)
		}
	}
	return lives, nil
}

// filedAt is the target the key was filed with by the filing whose check holds target: the revision that filed it after
// the plan last left it out, before the first revision that holds target, where the plan has moved it to target since.
func (life planLife) filedAt(target scorecard.Target) (scorecard.Target, bool) {
	holds := slices.IndexFunc(life, func(event planEvent) bool { return event.held && event.target == target })
	began := 0
	for at := range holds + 1 {
		if at > 0 && !life[at-1].held && !life[at-1].untargeted {
			began = at
		}
	}
	if holds < 0 {
		return scorecard.Target{}, false
	}
	return life[began].target, life[began].held && life[began].target != target
}

// say is the key's life in the plan in words: each filing, move, check with no target and leaving, by its revision.
func (life planLife) say() string {
	if len(life) == 0 {
		return "no revision of the plan files it"
	}
	said := make([]string, len(life))
	for at, event := range life {
		switch {
		case event.held && (at == 0 || !life[at-1].held && !life[at-1].untargeted):
			said[at] = fmt.Sprintf("filed at %v in %.12s", event.target, event.revision)
		case event.held:
			said[at] = fmt.Sprintf("moved to %v in %.12s", event.target, event.revision)
		case event.untargeted:
			said[at] = fmt.Sprintf("checked with no target in %.12s", event.revision)
		default:
			said[at] = fmt.Sprintf("left out in %.12s", event.revision)
		}
	}
	return strings.Join(said, "; ")
}
