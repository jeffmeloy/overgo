package plan

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// MatchingSkillRules reads skill.md in root and returns each rule line whose
// cited `(check: <pkg> <Test>, ...)` entries cover any path in stepFiles.
func MatchingSkillRules(root string, stepFiles []string) []string {
	if len(stepFiles) == 0 {
		return nil
	}
	data, err := os.ReadFile(filepath.Join(root, "skill.md"))
	if err != nil {
		return nil
	}
	normalized := make([]string, 0, len(stepFiles))
	for _, f := range stepFiles {
		clean := strings.TrimSuffix(strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(f)), "./"), "/")
		if clean != "" {
			normalized = append(normalized, clean)
		}
	}
	if len(normalized) == 0 {
		return nil
	}
	var matched []string
	for raw := range strings.Lines(string(data)) {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		_, afterCheck, hasCheck := strings.Cut(line, "(check: ")
		if !hasCheck {
			continue
		}
		checksText, _, closed := strings.Cut(afterCheck, ")")
		if !closed {
			continue
		}
		if ruleCoversFiles(checksText, normalized) {
			rule := stripRuleMarker(line)
			if !slices.Contains(matched, rule) {
				matched = append(matched, rule)
			}
		}
	}
	return matched
}

func ruleCoversFiles(checksText string, stepFiles []string) bool {
	for entry := range strings.SplitSeq(checksText, ",") {
		fields := strings.Fields(strings.TrimSpace(entry))
		if len(fields) < 2 {
			continue
		}
		pkg := strings.TrimSuffix(strings.TrimPrefix(filepath.ToSlash(fields[0]), "./"), "/")
		testName := fields[1]
		for _, f := range stepFiles {
			if f == pkg || strings.HasPrefix(f, pkg+"/") || strings.HasPrefix(pkg, f+"/") {
				return true
			}
			if f == "skill.md" && strings.Contains(testName, "Skill") {
				return true
			}
		}
	}
	return false
}

func stripRuleMarker(line string) string {
	if after, ok := strings.CutPrefix(line, "- "); ok {
		return strings.TrimSpace(after)
	}
	if dot := strings.Index(line, ". "); dot > 0 && dot <= 3 {
		allDigits := true
		for _, r := range line[:dot] {
			if r < '0' || r > '9' {
				allDigits = false
				break
			}
		}
		if allDigits {
			return strings.TrimSpace(line[dot+2:])
		}
	}
	return line
}
