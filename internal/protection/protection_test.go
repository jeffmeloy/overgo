package protection

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

func TestProtectionContract(t *testing.T) {
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, policyPath, `{
  "version": 1,
  "protected_branches": ["master"],
  "workflow": ".github/workflows/test.yml",
  "required_jobs": ["unit"],
  "host_enforcement_required": true
}`, 0o600)
	testcheck.WriteTextFile(t, root, ".github/workflows/test.yml", "name: test\non:\n  pull_request:\njobs:\n  unit:\n    runs-on: ubuntu-latest\n", 0o600)
	testcheck.NoError(t, Verify(root))

	testcheck.WriteTextFile(t, root, ".github/workflows/test.yml", "name: test\non: push\njobs:\n  unit:\n", 0o600)
	if err := Verify(root); err == nil {
		t.Fatal("Verify accepted a workflow without pull_request protection")
	}
}

func TestTheCheckoutKeepsItsProtectionContract(t *testing.T) {
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	testcheck.NoError(t, Verify(root))
}

const policyPath = ".github/protection.json"

type policy struct {
	Version                 uint16   `json:"version"`
	ProtectedBranches       []string `json:"protected_branches"`
	Workflow                string   `json:"workflow"`
	RequiredJobs            []string `json:"required_jobs"`
	HostEnforcementRequired bool     `json:"host_enforcement_required"`
}

// Verify checks the workflow declarations. Branch enforcement belongs to the host.
func Verify(root string) error {
	var contract policy
	if err := jsonfile.DecodeStrict(filepath.Join(root, policyPath), &contract); err != nil {
		return fmt.Errorf("protection policy: %w", err)
	}
	if contract.Version != 1 || len(contract.ProtectedBranches) == 0 ||
		len(contract.RequiredJobs) == 0 ||
		!contract.HostEnforcementRequired || !safeRelative(contract.Workflow) {
		return errors.New("protection policy: incomplete contract")
	}
	workflow, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(contract.Workflow)))
	if err != nil {
		return fmt.Errorf("protection workflow: %w", err)
	}
	workflowText := strings.ReplaceAll(string(workflow), "\r\n", "\n")
	if !strings.Contains(workflowText, "\n  pull_request:") {
		return errors.New("protection workflow: pull_request trigger missing")
	}
	for _, job := range contract.RequiredJobs {
		if !strings.Contains(workflowText, "\n  "+job+":") {
			return fmt.Errorf("protection workflow: required job %q missing", job)
		}
	}
	return nil
}

func safeRelative(path string) bool {
	clean := filepath.ToSlash(filepath.Clean(path))
	return path != "" && !filepath.IsAbs(path) && clean == path && clean != ".." && !strings.HasPrefix(clean, "../")
}
