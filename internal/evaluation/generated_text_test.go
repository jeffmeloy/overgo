package evaluation

import (
	"errors"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

func TestTextCalibrationDraw(t *testing.T) {
	t.Parallel()
	model := planID(t, artifact.KindModel, "panel")
	for _, request := range []struct {
		id            artifact.ID
		length, index int
	}{
		{artifact.ID{}, 3, 0}, {model, 4, 0}, {model, 3, -1}, {model, 3, textDraws},
	} {
		if _, err := TextCalibrationDraw(request.id, request.length, request.index); err == nil {
			t.Fatalf("accepted invalid development draw %+v", request)
		}
	}
	for _, length := range textLengths {
		for _, index := range []int{0, textDraws - 1} {
			draw := testcheck.Must(TextCalibrationDraw(model, length, index))(t)
			if !reflect.DeepEqual(draw, textDraw(model, length, index, true)) || !strings.Contains(draw.Source, "/calibration/") {
				t.Fatalf("wrong development source %q", draw.Source)
			}
		}
	}
}

func TestGeneratedTextTasksHoldComputedAnswers(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	runtime := &choiceTally{scores: map[string][]sequencescore.Score{}}
	c, store := fixtureCampaign(t, "generated-text", runtime)
	model := c.identity.Model

	// Check the rendered cases by hand, including the candidate the key names.
	keys := map[string]struct{ list, answer string }{
		"sum":     {"[53 78 39]", "0"}, // 170
		"even":    {"[26 73 12]", "2"},
		"minimum": {"[77 97 92]", "1"},
		"median":  {"[98 99 74]", "8"}, // 74, 98, 99
		"rises":   {"[93 56 98]", "1"},
	}
	draw := textDraw(model, 3, 0, true)
	for _, q := range draw.Cases {
		want := keys[q.Group]
		if !strings.HasPrefix(q.Prompt, "List: "+want.list+"\n") || q.Candidates[q.Answer] != want.answer {
			t.Fatalf("%s gives %q for %q, want %v", q.Group, q.Candidates[q.Answer], q.Prompt, want)
		}
	}
	if !reflect.DeepEqual(draw, textDraw(model, 3, 0, true)) || draw.Cases[0].Prompt == textDraw(planID(t, artifact.KindModel, "other"), 3, 0, true).Cases[0].Prompt {
		t.Fatal("draw is not reproducible and model-bound")
	}

	// Script the runner by prompt. The highest accuracy loses to a level
	// with more room to both break and mend. The longest level ties it by
	// complement, and the shorter wins.
	seen := map[string]bool{}
	for length, hits := range map[int]int{3: 5, 5: 3, 9: 2} {
		for index := range textDraws {
			for _, calibration := range []bool{true, false} {
				suite := textDraw(model, length, index, calibration)
				groups := map[string]bool{}
				for i, q := range suite.Cases {
					_, known := keys[q.Group]
					if !known || groups[q.Group] || seen[q.Prompt] || q.Candidates[q.Answer] != strconv.Itoa(q.Answer) {
						t.Fatalf("duplicate draw, broken group or key: %+v", q)
					}
					seen[q.Prompt], groups[q.Group] = true, true
					if index >= 2 {
						continue
					}
					scores := make([]sequencescore.Score, len(q.Candidates))
					for j := range scores {
						scores[j] = sequencescore.Score{Tokens: 1, LogProbability: -4}
					}
					selected := q.Answer
					if i >= hits || !calibration {
						selected = (selected + 1) % len(scores)
					}
					scores[selected].LogProbability = -1
					runtime.scores[q.Prompt] = scores
				}
				if len(groups) != len(keys) {
					t.Fatalf("missing groups: %v", groups)
				}
			}
		}
	}

	for _, counts := range [][2]int{{0, 1}, {1, -1}, {textDraws + 1, 1}, {1, textDraws + 1}} {
		if _, err := c.GeneratedText(ctx, counts[0], counts[1]); err == nil {
			t.Fatalf("accepted %v", counts)
		}
	}
	first := testcheck.Must(c.GeneratedText(ctx, 1, 0))(t)
	if first.Selected != 5 || len(first.Calibration) != 3 || first.Scored.Total != 0 || len(runtime.asked) != 15 {
		t.Fatalf("wrong calibration %+v (%d calls)", first, len(runtime.asked))
	}
	for i, want := range []float64{1, .6, .4} {
		level := first.Calibration[i]
		if level.Total != 5 || level.Previous != 0 || level.P == nil || *level.P != want {
			t.Fatalf("level %+v, want p=%g", level, want)
		}
	}
	next := testcheck.Must(c.GeneratedText(ctx, 2, 1))(t)
	if next.Selected != 5 || next.Scored.Total != 5 || next.Scored.Correct != 0 || next.Calibration[1].Previous != 5 || len(runtime.asked) != 35 {
		t.Fatalf("expanded calibration and wrong-answer scoring %+v (%d calls)", next, len(runtime.asked))
	}
	if groups := next.Calibration[1].Groups; len(groups) != 5 || groups[0].Total != 2 {
		t.Fatalf("each template should contribute one group across draws: %+v", groups)
	}
	head, _ := store.Head()
	again := testcheck.Must(c.GeneratedText(ctx, 2, 1))(t)
	if after, _ := store.Head(); after != head || again.Scored.Previous != 5 || again.Scored.Total != 0 || again.Scored.P != nil || len(runtime.asked) != 35 {
		t.Fatalf("repeated run wrote or scored a read case: %+v", again)
	}

	// A draw released to a failed attempt is spent too.
	runtime.stop = textDraw(model, 5, 1, false).Cases[1].Prompt
	if _, err := c.GeneratedText(ctx, 2, 2); !errors.Is(err, errTallyStopped) {
		t.Fatalf("lost failure: %v", err)
	}
	retry := testcheck.Must(c.GeneratedText(ctx, 2, 2))(t)
	if retry.Scored.Previous != 10 || retry.Scored.Total != 0 || len(runtime.asked) != 36 {
		t.Fatalf("retried an exposed draw: %+v", retry)
	}
}
