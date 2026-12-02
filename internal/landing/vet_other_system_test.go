package landing

import (
	"fmt"
	"strings"
	"testing"

	"overgo/internal/fsatomic"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheGateVetsTheOtherSystem verifies that the gate's cheap vet stage
// (and therefore its preflight) vets the tree for every supported operating
// system from fsatomic.SupportedSystems, refusing compile and vet errors in
// OS-specific files while passing valid cross-OS files.
func TestTheGateVetsTheOtherSystem(t *testing.T) {
	t.Parallel()
	const base = "// Package p is a fixture.\npackage p\n"
	fixture := newRowFixture(t, map[string]string{
		"p/p.go": base,
		"p/p_test.go": `package p

import (
	"os"
	"testing"
)

func TestOtherFilePresent(t *testing.T) {
	if _, err := os.Stat("p_other.go"); err != nil {
		t.Fatal(err)
	}
}
`,
	})
	testcheck.NoError(t, plan.Save(fixture.planPath(), plan.Plan{
		Campaign: "fixture",
		Items: []plan.Item{
			{ID: "row", Title: "row", Steps: []plan.Step{{ID: "do", Title: "row", Verify: "go test ./p -count=1 -run '^TestOtherFilePresent$'", Files: []string{"p"}}}},
		},
	}))
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "verify checks other file")

	preflight := func() (string, error) {
		t.Helper()
		var log strings.Builder
		_, err := Run(t.Context(), Options{
			Repo:      fixture.repo,
			Ref:       "row/do",
			Preflight: true,
			Log:       &log,
			Message:   []byte("row/do: cross-os change\n"),
		})
		return log.String(), err
	}

	for _, system := range fsatomic.SupportedSystems {
		// A file built only for system with a compile error must be refused (at fix on the host or vet for cross-OS).
		fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\n// Broken fails only on %s.\nfunc Broken() int { return missingSymbol }\n", system, system))
		if _, err := preflight(); err == nil || !strings.Contains(err.Error(), "missingSymbol") {
			t.Fatalf("compile error on %s ended as %v, want refusal naming missingSymbol", system, err)
		}

		// A file built only for system with a go vet error must also be refused at vet.
		fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\nimport \"fmt\"\n\n// Misformatted fails vet only on %s.\nfunc Misformatted() { fmt.Printf(\"%%d\", \"text\") }\n", system, system))
		if _, err := preflight(); err == nil || !strings.Contains(err.Error(), stagePrefix+"vet:") || !strings.Contains(err.Error(), "GOOS="+system) {
			t.Fatalf("vet error on %s ended as %v, want vet refusal naming GOOS=%s", system, err, system)
		}

		// A valid file built only for system passes preflight.
		fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\n// Ready builds and vets cleanly on %s.\nfunc Ready() int { return 1 }\n", system, system))
		log, err := preflight()
		if err != nil {
			t.Fatalf("valid %s file failed preflight: %v\nlog:\n%s", system, err, log)
		}
		if !strings.Contains(log, system) {
			t.Fatalf("preflight log did not note vetting %s:\n%s", system, log)
		}
	}
}
