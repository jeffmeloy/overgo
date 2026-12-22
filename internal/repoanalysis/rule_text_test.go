package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/testcheck"
)

// ruleMarkers are the forms skill.md writes a rule in: a condition and what follows from it, and the check that holds
// it. Text a session reads that holds one states a rule beside skill.md.
var ruleMarkers = []string{" => ", " <=> ", "(check: "}

// personWords are the words that state a rule as a person's: the guidance states every rule as the system's own.
var personWords = map[string]bool{
	"user": true, "users": true, "human": true, "humans": true,
	"owner": true, "owners": true, "operator": true, "operators": true,
}

// sessionTextSources are the commands that render the plan and worker prompts.
var sessionTextSources = []string{
	"cmd/plan/main.go", "cmd/plan/dispatch.go", "cmd/loop/session_prompt.go", "cmd/loop/init_config.go",
}

// personSources are the texts that state the system's own rules.
var personSources = []string{"skill.md", "cmd/plan/main.go"}

// linesWhere names each line of texts, by source and line, that holds says true of.
func linesWhere(texts map[string]string, holds func(line string) bool) []string {
	var found []string
	for source, text := range texts {
		for number, line := range strings.Split(text, "\n") {
			if holds(line) {
				found = append(found, source+" line "+strconv.Itoa(number+1)+": "+line)
			}
		}
	}
	return found
}

// ruleForm says a line states a rule in skill.md's form.
func ruleForm(line string) bool {
	return slices.ContainsFunc(ruleMarkers, func(marker string) bool { return strings.Contains(line, marker) })
}

// namesPerson says a line names a person; a path's segments are names.
func namesPerson(line string) bool {
	return slices.ContainsFunc(strings.FieldsFunc(strings.ToLower(line), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '-' && r != '_' && r != '/'
	}), func(word string) bool { return !strings.Contains(word, "/") && personWords[strings.Trim(word, "-")] })
}

// TestRuleTextLivesOnlyInSkillAndThePointer keeps doctrine out of prompts and the plan.
func TestRuleTextLivesOnlyInSkillAndThePointer(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	read := func(path string) string {
		return string(testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(path))))(t))
	}
	texts, persons := map[string]string{"docs/plan.json": read("docs/plan.json")}, map[string]string{"skill.md": read("skill.md")}
	for _, path := range sessionTextSources {
		files := token.NewFileSet()
		file := testcheck.Must(parser.ParseFile(files, filepath.Join(root, filepath.FromSlash(path)), nil, 0))(t)
		ast.Inspect(file, func(node ast.Node) bool {
			if literal, ok := node.(*ast.BasicLit); ok && literal.Kind == token.STRING {
				value := testcheck.Must(strconv.Unquote(literal.Value))(t)
				if texts[files.Position(literal.Pos()).String()] = value; slices.Contains(personSources, path) {
					persons[files.Position(literal.Pos()).String()] = value
				}
			}
			return true
		})
	}
	for _, line := range linesWhere(texts, ruleForm) {
		t.Errorf("rule text outside skill.md: %s", line)
	}
	for _, line := range linesWhere(persons, namesPerson) {
		t.Errorf("a rule names a person: %s", line)
	}
	if added := linesWhere(map[string]string{"a plan prompt": "dispatch => land"}, ruleForm); len(added) == 0 {
		t.Error("a rule in the plan prompt was not found")
	}
}
