//go:build wholetree

// The pinned restoration plan is read from the repository's history, outside the package: built apart, it runs in the
// landing's invariants stage.

package main

import (
	"encoding/json"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/scorecard"
	"overgo/internal/testcheck"
)

// TestTheRestorationPlanHoldsOnlyTheSixMatchedTargets holds the plan a campaign's close reads its restoration targets
// from (restorationPlan) to the owner's load-time-targets-cold answer (b8e6d3057): of its declines, only load-time rows
// of the seven named loads take another target than the one their row was filed to restore, the value its title names,
// and of those exactly the six 32725959b matched one by one (needle, Un-0, Fractale, timesfm, webssl and ViTXL), while
// pocket-tts keeps its own. The checkout's plan moves none of their targets (restorationTargets) but by filing a key again
// from a later record once its row landed, which holds it to its newest filing (TestARefiledKeyIsHeldByItsNewestFiling):
// the close publication at 615967c66 filed Un-0 video-gen's and Krea-2-Turbo image-gen's first output again, each to
// a target its rolling reference set since.
func TestTheRestorationPlanHoldsOnlyTheSixMatchedTargets(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	data := testcheck.Must(gitauthority.Query(t.Context(), root, "show", restorationPlan+":"+plan.Path))(t)
	var document struct {
		Items []struct {
			ID    string `json:"id"`
			Title string `json:"title"`
		} `json:"items"`
	}
	testcheck.NoError(t, json.Unmarshal(data, &document))
	targets := testcheck.Must(func() (map[string]scorecard.Target, error) {
		targets, _, err := planTargets(data, true)
		return targets, err
	}())(t)
	filed := regexp.MustCompile(`^Restore (.+) to (\S+) `)
	var substituted []string
	for _, item := range document.Items {
		target, checked := targets[item.ID]
		match := filed.FindStringSubmatch(item.Title)
		if !checked || match == nil {
			continue
		}
		title := testcheck.Must(strconv.ParseFloat(match[2], 64))(t)
		// A title prints the target to nine digits (scorecard.Gap.Title).
		if strconv.FormatFloat(target.Value, 'g', 9, 64) != strconv.FormatFloat(title, 'g', 9, 64) {
			substituted = append(substituted, match[1])
		}
	}
	slices.Sort(substituted)
	six := []string{"Fractale-350M-base generation load-time", "Un-0 image-gen load-time", "ViTXL_n08 reconstruction load-time",
		"needle seq2seq load-time", "timesfm-2.5-200m-transformers forecast load-time", "webssl-dino-to-rae-bridge reconstruction load-time"}
	if !slices.Equal(substituted, six) {
		t.Errorf("the restoration plan takes another target than filed for %q; want the six matched loads %q", substituted, six)
	}
	if len(targets) == 0 {
		t.Fatal("the restoration plan holds no decline")
	}
	held := testcheck.Must(restorationTargets(t.Context(), root, restorationPlan))(t)
	var refiled []string
	for key, target := range targets {
		switch now := held[key]; {
		case now == target:
		case now.Record != "" && now.Filing() != target.Filing():
			refiled = append(refiled, key)
		default:
			t.Errorf("%s is held to %v, the restoration plan's %v", key, now, target)
		}
	}
	if len(refiled) != 0 {
		t.Logf("declines filed again since the restoration plan: %v", refiled)
	}
	if extra := slices.DeleteFunc(slices.Collect(maps.Keys(held)), func(key string) bool { _, pinned := targets[key]; return pinned }); len(extra) != 0 {
		t.Logf("declines filed since the restoration plan: %v", extra)
	}
}
