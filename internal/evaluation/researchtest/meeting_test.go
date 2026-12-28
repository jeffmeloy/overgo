package researchtest

import (
	"errors"
	"fmt"
	"testing"

	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

func TestMeetingScreensAndGroupedGain(t *testing.T) {
	t.Parallel()
	models := []string{"a", "b", "c"}
	suite := evaluation.GeneratedAnswerSuite{Source: "test"}
	for i := range 14 {
		suite.Cases = append(suite.Cases, evaluation.GeneratedAnswerCase{
			Name: fmt.Sprint(i), Prompt: "question", Group: fmt.Sprint(i / 2), Answers: []string{"held"},
		})
	}
	draws := map[string]bool{}
	panel := testcheck.Must(Meetings(suite, models, func(m string, a MeetingArm, name, prompt string) (string, evaluation.ArmAttempt, error) {
		key := fmt.Sprintf("%s/%d/%s", m, a, name)
		if draws[key] || prompt != "question" {
			t.Fatalf("repeated draw or leaked reference %s %q", key, prompt)
		}
		if a >= TextJudge && (len(draws) < 14*2*3 || name == "0" || name == "1") {
			t.Fatal("judged before screening or reused a solved question")
		}
		draws[key] = true
		credit := m == "a" && a == NoTools && name == "0" || m == "c" && a == TextScreen && name == "1"
		if a == RecordingJudge && (m == "a" || m == "b" && name != "2" && name != "3") {
			credit = true
		}
		if credit {
			return "held", evaluation.ArmAttempt{ToolCalls: 1}, nil
		}
		return "", evaluation.ArmAttempt{Solved: true}, nil
	}))(t)
	if panel.Excluded != 2 || len(panel.Cases) != 12 || len(draws) != 14*6+12*6 {
		t.Fatalf("excluded %d judged %d draws %d", panel.Excluded, len(panel.Cases), len(draws))
	}
	a, b, c := panel.Readings["a"], panel.Readings["b"], panel.Readings["c"]
	if a.Power.Pairs != 6 || a.Power.Wins != 6 || a.GainTail != 1.0/64 || a.Verdict != "gain" || a.Candidate.ToolCalls != 12 || a.Reference.Solved != 0 ||
		b.GainTail != 1.0/32 || b.Verdict == "gain" || c.Candidate.Solved != 0 || c.Verdict == "gain" {
		t.Fatalf("grouping or model correction changed: %+v", panel.Readings)
	}
}

func TestMeetingRejectsMissingDraws(t *testing.T) {
	t.Parallel()
	q := evaluation.GeneratedAnswerCase{Name: "q", Group: "group", Prompt: "prompt", Answers: []string{"answer"}}
	s := evaluation.GeneratedAnswerSuite{Source: "test", Cases: []evaluation.GeneratedAnswerCase{q}}
	failure := errors.New("interrupted")
	run := func(string, MeetingArm, string, string) (string, evaluation.ArmAttempt, error) {
		return "", evaluation.ArmAttempt{}, failure
	}
	if _, err := Meetings(s, []string{"a"}, run); !errors.Is(err, failure) {
		t.Fatalf("missing draw scored: %v", err)
	}
	if _, err := Meetings(s, []string{"a", "a"}, run); err == nil || errors.Is(err, failure) {
		t.Fatal("accepted duplicate model")
	}
	panel := testcheck.Must(Meetings(s, []string{"a"}, func(_ string, a MeetingArm, _, _ string) (string, evaluation.ArmAttempt, error) {
		if a >= TextJudge {
			t.Fatal("judged an underpowered panel")
		}
		return "", evaluation.ArmAttempt{}, nil
	}))(t)
	if len(panel.Cases) != 1 || len(panel.Readings) != 0 {
		t.Fatal("missing underpowered panel")
	}
	s.Cases = append(s.Cases, q)
	if _, err := Meetings(s, []string{"a"}, run); err == nil || errors.Is(err, failure) {
		t.Fatal("accepted duplicate task")
	}
}
