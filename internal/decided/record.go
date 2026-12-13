// Package decided holds the numbers the owner decides and reads the decisions they answer. A decided constant's comment
// cites the decision it is and the landing that recorded the owner's answer ("decided <decision> at <landing>"): an
// answered decision leaves the plan at the next landing, whose message records its question and its answer, and
// RecordedAnswer reads them back through the repository's history.
package decided

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
)

// planFile is the plan's file in a checkout (plan.Path), read here without the plan package, whose import would reach
// every reader of the owner's decisions.
const planFile = "docs/plan.json"

// askedDecision is an open decision of a plan as its file holds it: its id and its question (plan.Decision).
type askedDecision struct {
	ID       string `json:"id"`
	Question string `json:"question"`
}

// askedDecisions are a plan's open decisions, the rest of its file aside.
type askedDecisions struct {
	Decisions []askedDecision `json:"decisions"`
}

// answeredOpening opens every statement that decision was answered: "decision <id> answered: ".
func answeredOpening(decision string) string {
	return "decision " + decision + " answered: "
}

// AnswerRecord states that decision, asked as question, was answered with answer, as a point of a landing's plan
// section, which internal/landing writes for each decision answered since the last landing: "decision <id> answered:
// <question> Answer: <answer>". It is the one form of that statement, which AnsweredLine reads back.
func AnswerRecord(decision, question, answer string) string {
	return answeredOpening(decision) + question + " Answer: " + answer
}

// AnsweredLine opens the line of a landing's message that records the answer to decision, asked as question: the plan
// section's point, "- ", and AnswerRecord up to its answer, which the rest of the line is.
func AnsweredLine(decision, question string) string {
	return "- " + AnswerRecord(decision, question, "")
}

// AnsweringLanding finds, in the repository at repo, the landing that recorded the owner's answer to decision, for a
// reader that knows the decision and not its landing: the oldest commit on HEAD's first-parent history whose message
// records an answer to it as RecordedAnswer reads one, with the question its plan had asked and the answer. A message
// that names the decision answered but is not its landing, its parent's plan asking no such decision, is passed over;
// a decision no landing on that history answered is an error that says why each such message was not.
func AnsweringLanding(ctx context.Context, repo, decision string) (commit, question, answer string, err error) {
	listed, err := gitauthority.Query(ctx, repo, "log", "--first-parent", "--reverse", "--fixed-strings", "--grep="+answeredOpening(decision), "--format=%H", "HEAD")
	if err != nil {
		return "", "", "", err
	}
	var passed []string
	for candidate := range strings.FieldsSeq(string(listed)) {
		question, answer, err := RecordedAnswer(ctx, repo, candidate, decision)
		if err != nil {
			passed = append(passed, err.Error())
			continue
		}
		return candidate, question, answer, nil
	}
	return "", "", "", fmt.Errorf("decided: no landing on HEAD's first-parent history records an answer to decision %s (%d messages name it: %s)", decision, len(passed), strings.Join(passed, "; "))
}

// RecordedAnswer reads, in the repository at repo, the answer the landing at commit recorded to decision and the
// question the plan it landed on had asked: the decision open in the plan of the commit's parent, and the line of its
// message that answers it (AnsweredLine). A commit outside HEAD's history, a parent plan that asks no such decision and
// a message that records no answer to it are each an error.
func RecordedAnswer(ctx context.Context, repo, commit, decision string) (question, answer string, err error) {
	full, err := gitauthority.Query(ctx, repo, "rev-parse", "--verify", "--quiet", commit+"^{commit}")
	if err != nil {
		return "", "", fmt.Errorf("names no commit: %w", err)
	}
	head, err := gitauthority.Query(ctx, repo, "rev-parse", "HEAD")
	if err != nil {
		return "", "", err
	}
	base, err := gitauthority.Query(ctx, repo, "merge-base", strings.TrimSpace(string(full)), strings.TrimSpace(string(head)))
	if err != nil {
		return "", "", err
	}
	if strings.TrimSpace(string(base)) != strings.TrimSpace(string(full)) {
		return "", "", fmt.Errorf("names %.12s, which is no landing of this checkout's history", full)
	}
	data, held, err := gitauthority.Blob(ctx, repo, commit+"^:"+planFile)
	if err != nil {
		return "", "", err
	}
	if !held {
		return "", "", fmt.Errorf("names %.12s, whose parent holds no plan", full)
	}
	var asked askedDecisions
	if err := json.Unmarshal(data, &asked); err != nil {
		return "", "", fmt.Errorf("names %.12s, whose parent's plan does not parse: %w", full, err)
	}
	at := slices.IndexFunc(asked.Decisions, func(open askedDecision) bool { return open.ID == decision })
	if at < 0 {
		return "", "", fmt.Errorf("names %.12s, whose parent's plan asks no decision %s: a landing records the answers to the decisions its plan asked", full, decision)
	}
	question = asked.Decisions[at].Question
	message, err := gitauthority.Query(ctx, repo, "show", "-s", "--format=%B", commit)
	if err != nil {
		return "", "", err
	}
	for line := range strings.Lines(string(message)) {
		if recorded, found := strings.CutPrefix(strings.TrimRight(line, "\n"), AnsweredLine(decision, question)); found {
			return question, strings.TrimSpace(recorded), nil
		}
	}
	return question, "", fmt.Errorf("names %.12s, whose message records no answer to decision %s", full, decision)
}
