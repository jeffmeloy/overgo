package plan

import (
	"fmt"
	"slices"
	"strings"

	"overgo/internal/scorecard/metric"
	"overgo/internal/verifycmd"
)

// ScopeChanges says each way after widens the scope of before or loosens its bounds, none where it does neither: a row or
// step added, the campaign line or the gaps it takes changed, or a bound dropped. A landing carries none
// (landing.Options.HoldScope): the owner makes them in docs/plan.json and commits it. Landing, ordering, noting and
// answering, a step split into parts of its row's checks, a loss the scorecard files for the campaign, and a retirement
// of work that holds no bound, a spent training attempt's among them, are the session's.
func ScopeChanges(before, after Plan) []string {
	var changes []string
	say := func(format string, arguments ...any) { changes = append(changes, fmt.Sprintf(format, arguments...)) }
	if before.Campaign != after.Campaign {
		say("rewrites the campaign line")
	}
	if !slices.Equal(before.CampaignGaps, after.CampaignGaps) {
		say("changes the campaign's gaps from %v to %v", before.CampaignGaps, after.CampaignGaps)
	}
	if before.ClosingBaseline != nil && (after.ClosingBaseline == nil || before.ClosingBaseline.Commit != after.ClosingBaseline.Commit) {
		say("moves the commit the close is judged against from %.12s", before.ClosingBaseline.Commit)
	}
	for _, held := range before.Obligations {
		if !slices.Contains(after.Obligations, held) {
			say("drops the obligation %s", held.Test)
		}
	}
	for _, accepted := range after.Replacements {
		if accepted.Accepts() && !slices.Contains(before.Replacements, accepted) {
			say("accepts %v in place of the target of %s", accepted.Pin, accepted.Key)
		}
	}
	for _, item := range after.Items {
		held, _ := exactPlanItem(before, item.ID)
		for _, step := range item.Steps {
			if _, known := ExactStep(before, item.ID, step.ID); !known && !before.filesLoss(item.ID, step) && !within(step.Verify, held.Steps) {
				say("adds %s/%s: %s", item.ID, step.ID, step.Title)
			}
		}
	}
	for _, item := range before.Items {
		now, _ := exactPlanItem(after, item.ID)
		for _, step := range item.Steps {
			if _, open := ExactStep(after, item.ID, step.ID); !open && gapKey(step.Verify) != "" && !strings.HasPrefix(gapKey(step.Verify), "scorecard-train-") && !within(step.Verify, now.Steps) {
				say("drops %s/%s, which holds a gap still open", item.ID, step.ID)
			}
		}
	}
	return changes
}

// gapKey is the key of the first scorecard gap verify reads, empty where it reads none.
func gapKey(verify string) string {
	fields := strings.Fields(verify)
	if at := slices.Index(fields, "-gap"); at >= 0 && at+1 < len(fields) {
		return fields[at+1]
	}
	return ""
}

// filesLoss says step is the one the scorecard files in the row item for a gap the campaign takes: checked by that gap,
// whose key names the row.
func (document Plan) filesLoss(item string, step Step) bool {
	key := gapKey(step.Verify)
	return key != "" && strings.HasPrefix(item, key) && !strings.Contains(step.Verify, "&&") &&
		slices.ContainsFunc(metric.GapKinds, func(kind metric.GapKind) bool {
			return document.TakesGap(kind) && strings.HasPrefix(key, "scorecard-"+string(kind)+"-")
		})
}

// within says the checks of steps run every command of check: the same command, or tests of the same packages and build
// settings that one of theirs names.
func within(check string, steps []Step) bool {
	part, err := verifycmd.ParseVerify(check)
	if err != nil || part.Composite || len(part.Segments) == 0 {
		return false
	}
	var whole []verifycmd.VerifySegment
	for _, step := range steps {
		parsed, err := verifycmd.ParseVerify(step.Verify)
		if err != nil || parsed.Composite {
			continue
		}
		whole = append(whole, parsed.Segments...)
	}
	lacks := func(all []string) func(string) bool {
		return func(one string) bool { return !slices.Contains(all, one) }
	}
	return !slices.ContainsFunc(part.Segments, func(segment verifycmd.VerifySegment) bool {
		return !slices.ContainsFunc(whole, func(held verifycmd.VerifySegment) bool {
			if !slices.Equal(held.Env, segment.Env) {
				return false
			}
			return slices.Equal(held.Fields, segment.Fields) || segment.Target != nil && held.Target != nil && len(segment.Target.Names) > 0 &&
				held.Short == segment.Short && slices.Equal(held.Flags, segment.Flags) &&
				!slices.ContainsFunc(segment.Packages, lacks(held.Packages)) && !slices.ContainsFunc(segment.Target.Names, lacks(held.Target.Names))
		})
	})
}
