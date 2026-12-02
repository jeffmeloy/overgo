package plan

import (
	"context"
	"fmt"
	"go/ast"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
)

// CampaignSize records a campaign's baseline syntax-node counts for written
// production Go, written test Go, and doctrine (skill.md) lines, alongside the
// start commit they were measured at, excluding evidence data such as fixtures
// and reference recordings. Shown as pressure on status and landing messages,
// never enforced as a gate refusal (SQA-595).
type CampaignSize struct {
	Commit     string `json:"commit,omitempty"`
	Production int    `json:"production"`
	Test       int    `json:"test"`
	Doctrine   int    `json:"doctrine"`
}

// FormatDelta formats current size against baseline as pressure text.
func (s CampaignSize) FormatDelta(baseline CampaignSize) string {
	return fmt.Sprintf("production %d (%+d), test %d (%+d), doctrine %d (%+d)",
		s.Production, s.Production-baseline.Production,
		s.Test, s.Test-baseline.Test,
		s.Doctrine, s.Doctrine-baseline.Doctrine)
}

// CountWrittenNodes counts syntax nodes of non-generated, non-testdata Go
// files in snapshot, selecting either test files (tests=true) or production
// files (tests=false).
func CountWrittenNodes(snapshot gosyntax.Snapshot, tests bool) int {
	nodes := 0
	for _, file := range snapshot.Files {
		if file.Test != tests || strings.Contains("/"+file.Path, "/testdata/") {
			continue
		}
		syntax, err := file.Syntax()
		if generated, _ := file.Generated(); err != nil || generated {
			continue
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			if node != nil {
				nodes++
			}
			return true
		})
	}
	return nodes
}

// MeasureCampaignSize measures written production Go nodes, test Go nodes, and
// skill.md line count under root.
func MeasureCampaignSize(root string) (CampaignSize, error) {
	snapshot, err := gosyntax.DiscoverGo(root, "cmd", "internal")
	if err != nil {
		return CampaignSize{}, err
	}
	doctrine := 0
	if raw, err := os.ReadFile(filepath.Join(root, "skill.md")); err == nil {
		for line := range strings.Lines(string(raw)) {
			if strings.TrimSpace(line) != "" {
				doctrine++
			}
		}
	}
	commit := ""
	if _, err := os.Stat(filepath.Join(root, ".git")); err == nil {
		if raw, err := gitauthority.Query(context.Background(), root, "rev-parse", "--short", "HEAD"); err == nil {
			commit = strings.TrimSpace(string(raw))
		}
	}
	return CampaignSize{
		Commit:     commit,
		Production: CountWrittenNodes(snapshot, false),
		Test:       CountWrittenNodes(snapshot, true),
		Doctrine:   doctrine,
	}, nil
}
