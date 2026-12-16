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
	"overgo/internal/plan"
	"overgo/internal/scorecard"
)

// restorationInventory prints what the history says of each restoration target of targets, once each by its key
// (scorecard.History.Restorations): its cell and target; the key's life in the plan in the checkout at root
// (planLives), where a target the plan moved keeps the target its decline was filed with and the readings that set it;
// each reading that set a target, what the target adds to it, the conditions it was read under and the serving attempts
// it was read from, with what their own records state of its page-cache start (scorecard.RestorationSource.Recovery),
// the one reading of it -gap and a campaign's close judge by; why the target is open; and what its matched control says
// beside that history (replaced, scorecard.DecideReplacement), which leaves the history's own verdict as it is. It reads,
// and grants nothing.
func restorationInventory(ctx context.Context, output io.Writer, root string, history scorecard.History, targets map[string]scorecard.Target,
	replaced []scorecard.ReplacedRestoration) error {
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
	earlier, err := history.Restorations(filed)
	if err != nil {
		return err
	}
	for _, restoration := range earlier {
		original[restoration.Key] = restoration
	}
	inventory, err := history.Restorations(targets)
	if err != nil {
		return err
	}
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
				fmt.Fprintf(output, "  target %g: set by %s: %g %s, allowed %g, under %s\n    %d attempts: %s\n    %s\n", set.Target.Value, source.From, source.Value, source.Unit,
					source.Allowed, source.Conditions(), len(source.Attempts), joinIDs(source.Attempts), source.Recovery)
			}
		}
		if restoration.Open == "" {
			fmt.Fprintf(output, "  back at its target\n")
		} else {
			fmt.Fprintf(output, "  open: %s\n", strings.TrimPrefix(restoration.Open, restoration.Key+" is open: "))
		}
		if at := slices.IndexFunc(replaced, func(one scorecard.ReplacedRestoration) bool { return one.Key == restoration.Key }); at >= 0 {
			fmt.Fprintf(output, "  control: %s: %s\n", replaced[at].Outcome, replaced[at].Why)
		}
	}
	return nil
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
		filed, untargeted, err := planTargets(data, true)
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
