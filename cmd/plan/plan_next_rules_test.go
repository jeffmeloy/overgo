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

// TestPlanNextLeavesDoctrineToSkillMD verifies SQA-576: cmd/plan -next prints
// the dispatched step with its land command and does not reprint skill.md rule
// lines; it suggests no preflight, a landing committing right after its cheap
// stages (cheap-stages-once).
func TestPlanNextLeavesDoctrineToSkillMD(t *testing.T) {
	root := t.TempDir()
	skill := "# Doctrine\n- landing rule for scope checks (check: internal/landing TestReachInvariants)\n"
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
	if strings.Contains(got, "preflight: go run") || !strings.Contains(got, "land: go run ./cmd/loop -land demo/do -message-file -") {
		t.Fatalf("plan -next output suggests a preflight or misses the land line:\n%s", got)
	}
	if strings.Contains(got, "rule: ") {
		t.Fatalf("plan -next output unexpectedly reprinted skill.md rules:\n%s", got)
	}
}
