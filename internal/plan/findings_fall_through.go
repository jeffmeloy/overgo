package plan

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/strictjson"
)

// FindingsRegister is the register a review session writes its findings into, beside the plan.
const FindingsRegister = "docs/sqa_findings.json"

// openFinding is a finding as the review writes it, ordered in the register by severity from most severe first: its id,
// the files it cites, the input that shows it, what is expected of that input and what actually happens. A finding is
// open while the register holds it; one closed leaves it.
type openFinding struct {
	ID       string   `json:"id"`
	Files    []string `json:"files"`
	Input    string   `json:"input"`
	Expected string   `json:"expected"`
	Actual   string   `json:"actual"`
}

// named is the finding as a line names it, "SQA-n: what actually happens".
func (f openFinding) named() string { return f.ID + ": " + f.Actual }

// readFindings reads the register's findings, each held to openFinding's fields: a finding naming another, its status,
// severity or title, is refused, so a review writes no field no program reads.
func readFindings(register []byte) ([]openFinding, error) {
	var read struct {
		Findings []json.RawMessage `json:"findings"`
	}
	if err := json.Unmarshal(register, &read); err != nil {
		return nil, err
	}
	findings := make([]openFinding, len(read.Findings))
	for index, finding := range read.Findings {
		if err := strictjson.DecodeBytes(finding, &findings[index]); err != nil {
			return nil, fmt.Errorf("%s: finding %d of %d holds id, files, input, expected and actual alone: %w",
				FindingsRegister, index+1, len(read.Findings), err)
		}
	}
	return findings, nil
}

// FindingsTouching are the findings that cite a path of paths, written "SQA-n: what actually happens; cites path, ...":
// the ones a change to those paths may move, which its landing's message names.
func FindingsTouching(register []byte, paths []string) ([]string, error) {
	findings, err := readFindings(register)
	var touching []string
	for _, finding := range findings {
		var cited []string
		for _, file := range finding.Files {
			if slices.Contains(paths, file) && !slices.Contains(cited, file) {
				cited = append(cited, file)
			}
		}
		if len(cited) > 0 {
			touching = append(touching, finding.named()+"; cites "+strings.Join(cited, ", "))
		}
	}
	return touching, err
}
