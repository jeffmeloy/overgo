package plan

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"unicode"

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

// answeredAs is the text of the finding an answer answers, the first 12 hex digits of the SHA-256 of its input, expected
// and actual: an answer that names another text answered the finding before the review rewrote it.
func (f openFinding) answeredAs() string {
	sum := sha256.Sum256([]byte(f.Input + "\x00" + f.Expected + "\x00" + f.Actual))
	return hex.EncodeToString(sum[:])[:answeredDigits]
}

// answeredDigits is how many hex digits of a finding's digest an answer names it by.
const answeredDigits = 12

// triageImplemented marks a finding the lead answered with rows, waiting for a recheck of its input against what it
// expects to close or reopen it, and triageDeclined marks one the lead will not work, its note saying why.
const (
	triageImplemented = "implemented"
	triageDeclined    = "declined"
)

// readFindings reads the register's findings, each held to openFinding's fields: a finding naming another, its status,
// severity or title, is refused, so a review writes no field no program reads. The register holds more beside its
// findings, the lead's triage among them.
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

// FindingsToFile returns every open finding in register order (the reviewer's severity order, most severe first) that
// no row of the plan names yet and no implemented or declined answer covers, written "SQA-n: what actually happens".
// Answer digests are stamped automatically on commit (StampTriageAnswers) rather than copied from dispatch lines.
func FindingsToFile(document Plan, register []byte) ([]string, error) {
	findings, err := readFindings(register)
	if err != nil {
		return nil, err
	}
	// An answer counts only for the text it names and only when implemented or declined; no deferral hides a finding.
	var triage struct {
		Triage struct {
			Findings map[string]struct {
				Action   string `json:"action"`
				Answered string `json:"answered"`
			} `json:"findings"`
		} `json:"master_lead_triage"`
	}
	if err := json.Unmarshal(register, &triage); err != nil {
		return nil, err
	}
	findings = slices.DeleteFunc(findings, func(finding openFinding) bool {
		answer := triage.Triage.Findings[finding.ID]
		answered := answer.Answered == finding.answeredAs() && slices.Contains([]string{triageImplemented, triageDeclined}, answer.Action)
		return namedByARow(document, finding.ID) || answered
	})
	filed := make([]string, len(findings))
	for index, finding := range findings {
		filed[index] = finding.named()
	}
	return filed, nil
}

// StampTriageAnswers stamps the exact answeredAs digest onto every added or
// modified master_lead_triage.findings entry whose finding is open in
// candidateRegister, leaving untouched entries unchanged so a review rewrite of
// an open finding still re-opens it until the triage entry is updated (SQA-567).
func StampTriageAnswers(baseRegister, candidateRegister []byte) ([]byte, bool, error) {
	if len(bytes.TrimSpace(candidateRegister)) == 0 {
		return candidateRegister, false, nil
	}
	var doc map[string]any
	if err := json.Unmarshal(candidateRegister, &doc); err != nil {
		return nil, false, err
	}
	triageObj, ok := doc["master_lead_triage"].(map[string]any)
	if !ok {
		return candidateRegister, false, nil
	}
	candEntries, ok := triageObj["findings"].(map[string]any)
	if !ok || len(candEntries) == 0 {
		return candidateRegister, false, nil
	}
	findings, err := readFindings(candidateRegister)
	if err != nil {
		return nil, false, err
	}
	digests := make(map[string]string, len(findings))
	for _, finding := range findings {
		digests[finding.ID] = finding.answeredAs()
	}
	baseEntries := canonicalTriageEntries(baseRegister)
	changed := false
	for id, raw := range candEntries {
		digest, open := digests[id]
		if !open {
			continue
		}
		entry, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		candJSON, err := json.Marshal(entry)
		if err != nil {
			return nil, false, err
		}
		baseJSON, existed := baseEntries[id]
		if existed && string(candJSON) == baseJSON {
			continue
		}
		if current, _ := entry["answered"].(string); current != digest {
			entry["answered"] = digest
			changed = true
		}
	}
	if !changed {
		return candidateRegister, false, nil
	}
	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, false, err
	}
	return append(out, '\n'), true, nil
}

func canonicalTriageEntries(register []byte) map[string]string {
	entries := map[string]string{}
	if len(bytes.TrimSpace(register)) == 0 {
		return entries
	}
	var doc map[string]any
	if json.Unmarshal(register, &doc) != nil {
		return entries
	}
	triageObj, ok := doc["master_lead_triage"].(map[string]any)
	if !ok {
		return entries
	}
	rawEntries, ok := triageObj["findings"].(map[string]any)
	if !ok {
		return entries
	}
	for id, raw := range rawEntries {
		if encoded, err := json.Marshal(raw); err == nil {
			entries[id] = string(encoded)
		}
	}
	return entries
}

// namedByARow says a row of the plan names the finding: its title, a step's title or a step's reasoning holds the id,
// not followed by another digit, so SQA-33 is not named by SQA-334.
func namedByARow(document Plan, id string) bool {
	names := func(text string) bool {
		for rest := text; ; {
			at := strings.Index(rest, id)
			if at < 0 {
				return false
			}
			rest = rest[at+len(id):]
			if rest == "" || !unicode.IsDigit([]rune(rest)[0]) {
				return true
			}
		}
	}
	return slices.ContainsFunc(document.Items, func(item Item) bool {
		return names(item.Title) || slices.ContainsFunc(item.Steps, func(step Step) bool { return names(step.Title) || names(step.Rationale) })
	})
}
