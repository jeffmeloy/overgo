package researchtest

import (
	"fmt"

	"overgo/internal/evaluation"
)

// MeetingArm identifies a separate draw. Screen answers are never
// compared with the recording arm, even on a retained question.
type MeetingArm int

const (
	NoTools MeetingArm = iota
	TextScreen
	TextJudge
	RecordingJudge
)

// MeetingPanel holds the common question set after every model has
// attempted both screens. All models face the same retained recordings.
type MeetingPanel struct {
	Cases    []evaluation.GeneratedAnswerCase
	Excluded int
	Readings map[string]evaluation.ArmReading
}

type MeetingRun func(string, MeetingArm, string, string) (string, evaluation.ArmAttempt, error)

func (run MeetingRun) ask(m string, a MeetingArm, q evaluation.GeneratedAnswerCase, transforms []string) (evaluation.ArmAttempt, error) {
	text, attempt, err := run(m, a, q.Name, q.Prompt)
	if err != nil {
		return attempt, fmt.Errorf("meeting %s model %s arm %d: %w", q.Name, m, a, err)
	}
	_, attempt.Solved = q.Score(text, transforms)
	return attempt, nil
}

// ScreenMeetings screens the full suite before starting either judged arm.
// The callback receives no references. Its answer is scored against
// the human labels here, independently of the model and the tools.
func ScreenMeetings(suite evaluation.GeneratedAnswerSuite, models []string, run MeetingRun) (MeetingPanel, error) {
	var panel MeetingPanel
	names := map[string]bool{}
	for _, model := range models {
		if model == "" || names[model] {
			return panel, fmt.Errorf("invalid or repeated meeting model %q", model)
		}
		names[model] = true
	}
	if run == nil || suite.Source == "" || len(names) == 0 || len(suite.Cases) == 0 {
		return panel, fmt.Errorf("missing model or meeting tasks")
	}
	groups := map[string]string{}
	for _, q := range suite.Cases {
		if q.Group == "" || q.Prompt == "" || q.Name == "" || groups[q.Name] != "" || len(q.Answers) == 0 {
			return panel, fmt.Errorf("invalid meeting task %q", q.Name)
		}
		groups[q.Name] = q.Group
	}
	drop := map[string]bool{}
	for _, m := range models {
		for _, a := range []MeetingArm{NoTools, TextScreen} {
			for _, q := range suite.Cases {
				result, err := run.ask(m, a, q, suite.Transforms)
				if err != nil {
					return panel, err
				}
				if result.Solved {
					drop[q.Name] = true
				}
			}
		}
	}
	panel.Excluded = len(drop)
	for _, q := range suite.Cases {
		if !drop[q.Name] {
			panel.Cases = append(panel.Cases, q)
		}
	}
	return panel, nil
}

// Meetings uses new draws on the common panel. An impossible comparison
// stops before spending any of the judged budget.
func Meetings(suite evaluation.GeneratedAnswerSuite, models []string, run MeetingRun) (MeetingPanel, error) {
	panel, err := ScreenMeetings(suite, models, run)
	if err != nil {
		return panel, err
	}
	panel.Readings = map[string]evaluation.ArmReading{}
	groups := map[string]bool{}
	for _, q := range panel.Cases {
		groups[q.Group] = true
	}
	if evaluation.ModelSignPower(len(groups), len(models)).Wins == 0 {
		return panel, nil
	}
	for _, m := range models {
		var tasks []evaluation.PairedTask
		for _, q := range panel.Cases {
			before, err := run.ask(m, TextJudge, q, suite.Transforms)
			if err != nil {
				return panel, err
			}
			after, err := run.ask(m, RecordingJudge, q, suite.Transforms)
			if err != nil {
				return panel, err
			}
			tasks = append(tasks, evaluation.PairedTask{ID: q.Name, Group: q.Group, Reference: []evaluation.ArmAttempt{before}, Candidate: []evaluation.ArmAttempt{after}})
		}
		result, err := evaluation.CompareModelArms(suite.Source, "public meetings, training overlap possible", tasks, len(models))
		if err != nil {
			return panel, err
		}
		panel.Readings[m] = result
	}
	return panel, nil
}
