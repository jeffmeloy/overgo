package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestPlanNextPrintsMatchingSkillRules verifies that cmd/plan -next prints
// the skill.md rules whose cited checks cover the dispatched step's files,
// while omitting unrelated rules.
func TestPlanNextPrintsMatchingSkillRules(t *testing.T) {
	root := t.TempDir()
	skill := `# Doctrine
- landing rule for scope checks (check: internal/landing TestReachInvariants, cmd/plan TestOnlyAConsolidationTakesACount)
- store rule for durability (check: internal/overgodb TestCommitIsIdempotentByKeyAndContent)
- skill form rule (check: internal/repoanalysis TestEverySkillLineOutsideJudgementCitesItsCheck)
`
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "skill.md"), []byte(skill), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o755))
	_ = testcheck.Must(commandInput(root, nil, "git", "init", "-q"))(t)
	_ = testcheck.Must(commandInput(root, nil, "git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-q", "--allow-empty", "-m", "init"))(t)

	doc := plan.Plan{
		Campaign: "test-rules",
		Items: []plan.Item{{
			ID:    "demo",
			Title: "Demo item",
			Steps: []plan.Step{{
				ID:     "do",
				Title:  "Edit landing scope",
				Verify: "go test ./internal/landing",
				Files:  []string{"internal/landing/scope.go"},
			}},
		}},
	}
	testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), doc))
	t.Chdir(root)

	var out bytes.Buffer
	testcheck.NoError(t, printDispatch(cli{next: true}, nil, &out))
	got := out.String()
	if !strings.Contains(got, "rule: landing rule for scope checks") {
		t.Fatalf("plan -next output did not include matching skill.md rule:\n%s", got)
	}
	if strings.Contains(got, "store rule for durability") {
		t.Fatalf("plan -next output included unrelated store rule:\n%s", got)
	}

	// Verify skill.md edits surface rules whose check names Skill.
	doc.Items[0].Steps[0].Files = []string{"skill.md"}
	testcheck.NoError(t, plan.Save(filepath.Join(root, filepath.FromSlash(plan.Path)), doc))
	out.Reset()
	testcheck.NoError(t, printDispatch(cli{next: true}, nil, &out))
	got = out.String()
	if !strings.Contains(got, "rule: skill form rule") {
		t.Fatalf("plan -next for skill.md did not include skill form rule:\n%s", got)
	}
}
