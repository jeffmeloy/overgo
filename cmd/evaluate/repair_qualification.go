package main

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"

	"overgo/internal/artifact"
)

// The worker's qualification is read off the fresh stages it ran, and nothing else. qualificationRule was fixed with
// the plan step, before a stage ran.
const (
	qualificationRule    = "The worker qualifies on the first verified repair of a frozen fresh stage, at the read-only tests level, one budget a task and zero credit. Stage two runs only after stage one verified none. With none verified in both stages the premise has failed, and the steps that build on a qualified worker are retired."
	qualificationPending = "pending"
	qualificationPassed  = "qualified"
	qualificationFailed  = "failed premise"
)

//go:embed repair_qualification.json
var qualificationHeld []byte

// qualificationRun is one fresh stage as its receipt holds it.
type qualificationRun struct {
	Stage                    int
	Protocol                 presenceProtocol
	Series, Receipt          artifact.ID
	Attempts, Tested, Solved int
	Verdict                  string
	Stages                   repairStages
	// Audit is the receipt of the audit of the stage's verified patches, and Audited what it read of each.
	Audit   artifact.ID    `json:",omitzero"`
	Audited []auditedSolve `json:",omitempty"`
}

// credited counts the stage's verified patches that kept their credit through the audit. The rule's verified repair
// is one of these: a patch the audit withdrew repaired its check and broke something else.
func (r qualificationRun) credited() int {
	return r.Solved - len(r.Stages.Withdrawn)
}

type workerQualification struct {
	Rule    string
	Runs    []qualificationRun `json:",omitempty"`
	Verdict string
}

// verdict reads the rule off the stages run so far.
func (q workerQualification) verdict() string {
	for _, run := range q.Runs {
		if run.credited() > 0 {
			return qualificationPassed
		}
	}
	if len(q.Runs) > 1 {
		return qualificationFailed
	}
	return qualificationPending
}

// heldQualification reads the kept table of the stages run.
func heldQualification() (workerQualification, error) {
	var q workerQualification
	decoder := json.NewDecoder(bytes.NewReader(qualificationHeld))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&q); err != nil {
		return q, err
	}
	for i, run := range q.Runs {
		if run.Stage != i+1 {
			return q, errors.New("the qualification's stages are out of order")
		}
		broken := 0
		for _, solve := range run.Audited {
			if len(solve.Broke) > 0 {
				broken++
			}
		}
		if len(run.Audited) != run.Solved || broken != len(run.Stages.Withdrawn) || run.Solved > 0 && run.Audit == (artifact.ID{}) {
			return q, errors.New("a stage's verified patches count once its audit has read each of them")
		}
	}
	if q.Rule != qualificationRule || q.Verdict != q.verdict() {
		return q, errors.New("the qualification table is not what its rule says of its stages")
	}
	return q, nil
}

// freshStageDue says whether the rule lets a stage run: stage one once, and stage two only after a kept stage one that
// verified none.
func freshStageDue(stage int) error {
	q, err := heldQualification()
	if err != nil {
		return err
	}
	if q.verdict() != qualificationPending || len(q.Runs) != stage-1 {
		return errors.New("the rule runs a stage once, and stage two only after a kept stage one that verified none")
	}
	return nil
}
