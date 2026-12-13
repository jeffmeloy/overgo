package plan

import (
	"fmt"
	"strings"

	"overgo/internal/worklease"
)

// CampaignObligation is a test whose pass certifies a campaign's current behaviour (linux-evidence/audit): the test as
// <package>.<Test>, the commit whose fix its pass must follow, and why, the finding the fix closed. A campaign's verdict
// holds it to a pass kept at that commit or one descending from it, with the functions its run and its processes
// executed recorded: no pass from before the fix, and no package-reach fallback in place of an executed reach.
type CampaignObligation struct {
	Test  string `json:"test"`
	Since string `json:"since"`
	Why   string `json:"why"`
}

// validPairedEvidence refuses a paired protocol named twice or by no path.
func validPairedEvidence(paths []string) error {
	named := map[string]bool{}
	for _, path := range paths {
		if strings.TrimSpace(path) == "" || named[path] {
			return fmt.Errorf("plan: campaign paired evidence %q names no protocol once", path)
		}
		named[path] = true
	}
	return nil
}

// validObligations refuses an obligation that names no test as <package>.<Test>, no commit, or no reason, or a test twice.
func validObligations(obligations []CampaignObligation) error {
	named := map[string]bool{}
	for _, obligation := range obligations {
		at := strings.LastIndex(obligation.Test, ".")
		if at <= 0 || !strings.HasPrefix(obligation.Test[at+1:], "Test") || named[obligation.Test] || !worklease.ValidCommit(obligation.Since) ||
			strings.TrimSpace(obligation.Why) == "" {
			return fmt.Errorf("plan: campaign obligation %q names no test as <package>.<Test> once, no commit it follows, or no reason", obligation.Test)
		}
		named[obligation.Test] = true
	}
	return nil
}
