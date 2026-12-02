package plan

import (
	"bytes"
	"cmp"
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

// The severities an empty plan falls through to, most urgent first; a finding of any other is filed only when the owner
// names it, so "never idle" never turns the register into endless low-value commits.
var fallThroughSeverities = []string{"P1", "P2"}

// openFinding is a finding as the review writes it (owner, 2026-11-14): its id and severity, the files it cites, the
// input that shows it, what is expected of that input and what actually happens. A finding is open while the register
// holds it; one closed leaves it.
type openFinding struct {
	ID       string   `json:"id"`
	Severity string   `json:"severity"`
	Files    []string `json:"files"`
	Input    string   `json:"input"`
	Expected string   `json:"expected"`
	Actual   string   `json:"actual"`
}

// named is the finding as a line names it, "SQA-n (Pn): what actually happens".
func (f openFinding) named() string { return f.ID + " (" + f.Severity + "): " + f.Actual }

// answeredAs is the text of the finding an answer answers, the first 12 hex digits of the SHA-256 of its input, expected
// and actual: an answer that names another text answered the finding before the review rewrote it.
func (f openFinding) answeredAs() string {
	sum := sha256.Sum256([]byte(f.Input + "\x00" + f.Expected + "\x00" + f.Actual))
	return hex.EncodeToString(sum[:])[:answeredDigits]
}

// answeredDigits is how many hex digits of a finding's digest an answer names it by.
const answeredDigits = 12

// triageDeferred is the lead's triage of a finding whose deciding evidence the next measurement run records,
// triageImplemented of one the lead answered with rows, which waits for a recheck of its input against what it expects
// to close or reopen it, and triageDeclined of one the lead will not work, its note saying why.
const (
	triageDeferred    = "deferred"
	triageImplemented = "implemented"
	triageDeclined    = "declined"
)

// readFindings reads the register's findings, each held to openFinding's fields: a finding naming another, its status
// or its title, is refused, so a review writes no field no program reads. The register holds more beside its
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
			return nil, fmt.Errorf("%s: finding %d of %d holds id, severity, files, input, expected and actual alone: %w",
				FindingsRegister, index+1, len(read.Findings), err)
		}
	}
	return findings, nil
}

// FindingsTouching are the findings that cite a path of paths, written "SQA-n (Pn): what actually happens; cites path,
// ...": the ones a change to those paths may move, which its landing's message names.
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

// FindingsToFile are the findings an empty plan falls through to before the full measurement run: those at P1 and then
// P2, each that no row of the plan names yet and no answer answers, written "SQA-n (Pn): what actually happens".
// Answer digests are stamped automatically on commit (StampTriageAnswers) rather than copied from dispatch lines
// (SQA-567). A register that holds none, or a plan whose rows name each, leaves the measurement run next.
func FindingsToFile(document Plan, register []byte) ([]string, error) {
	findings, err := readFindings(register)
	if err != nil {
		return nil, err
	}
	// A finding the lead deferred to the run's record waits for that run, and so never holds it back (SQA-266). An answer
	// counts for the text it names: nine findings the review rewrote after their answers kept them, and sat unread
	// through every landing to efa59bd59 (triage-current).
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
		answered := answer.Answered == finding.answeredAs() && slices.Contains([]string{triageDeferred, triageImplemented, triageDeclined}, answer.Action)
		return !slices.Contains(fallThroughSeverities, finding.Severity) || namedByARow(document, finding.ID) || answered
	})
	slices.SortStableFunc(findings, func(a, b openFinding) int {
		return cmp.Compare(slices.Index(fallThroughSeverities, a.Severity), slices.Index(fallThroughSeverities, b.Severity))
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
