package landing

import (
	"fmt"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestTheGateVetsTheOtherSystem verifies that the gate's cheap vet stage
// (and therefore its preflight) vets the tree for the other of windows and
// linux as well as the host, refusing compile and vet errors in files built
// only on the other system while passing valid cross-OS files.
func TestTheGateVetsTheOtherSystem(t *testing.T) {
	t.Parallel()
	other := otherSystem(testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t).OS)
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
			{ID: "row", Title: "row", Steps: []plan.Step{{ID: "do", Title: "row", Verify: "go test ./p -count=1 -run '^TestOtherFilePresent$'"}}},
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

	// A file built only for the other OS with a compile error must be refused at vet.
	fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\n// Broken fails only on the other system.\nfunc Broken() int { return missingSymbol }\n", other))
	if _, err := preflight(); err == nil || !strings.Contains(err.Error(), stagePrefix+"vet:") || !strings.Contains(err.Error(), "GOOS="+other) {
		t.Fatalf("compile error on %s ended as %v, want vet refusal naming GOOS=%s", other, err, other)
	}

	// A file built only for the other OS with a go vet error must also be refused at vet.
	fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\nimport \"fmt\"\n\n// Misformatted fails vet only on the other system.\nfunc Misformatted() { fmt.Printf(\"%%d\", \"text\") }\n", other))
	if _, err := preflight(); err == nil || !strings.Contains(err.Error(), stagePrefix+"vet:") || !strings.Contains(err.Error(), "GOOS="+other) {
		t.Fatalf("vet error on %s ended as %v, want vet refusal naming GOOS=%s", other, err, other)
	}

	// A valid file built only for the other OS passes preflight.
	fixture.write("p/p_other.go", fmt.Sprintf("//go:build %s\n\npackage p\n\n// Ready builds and vets cleanly on the other system.\nfunc Ready() int { return 1 }\n", other))
	log, err := preflight()
	if err != nil {
		t.Fatalf("valid %s file failed preflight: %v\nlog:\n%s", other, err, log)
	}
	if !strings.Contains(log, other) {
		t.Fatalf("preflight log did not note vetting %s:\n%s", other, log)
	}
}
