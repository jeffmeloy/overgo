package plan

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestCampaignBaselineRecordsAndValidatesSize(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "sample", "testdata"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "sample", "sample.go"), []byte("package sample\n\nfunc F() int { return 1 }\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "sample", "sample_test.go"), []byte("package sample\n\nimport \"testing\"\n\nfunc TestF(t *testing.T) { t.Parallel() }\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "sample", "testdata", "ignored.go"), []byte("package ignored\n\nfunc X() {}\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "skill.md"), []byte("# Intent\n\n- rule one\n- rule two\n"), 0o600))

	size := testcheck.Must(MeasureCampaignSize(root))(t)
	if size.Production <= 0 || size.Test <= 0 || size.Doctrine != 3 {
		t.Fatalf("MeasureCampaignSize = %+v, want positive production/test and doctrine=3", size)
	}
	delta := (CampaignSize{Production: size.Production + 5, Test: size.Test - 2, Doctrine: 4}).FormatDelta(size)
	if !strings.Contains(delta, "(+5)") || !strings.Contains(delta, "(-2)") || !strings.Contains(delta, "doctrine 4 (+1)") {
		t.Fatalf("FormatDelta = %q", delta)
	}

	path := filepath.Join(root, "plan.json")
	doc := Plan{Campaign: "fixture", Baseline: &size}
	testcheck.NoError(t, Save(path, doc))
	loaded := testcheck.Must(Load(path))(t)
	if loaded.Baseline == nil || *loaded.Baseline != size {
		t.Fatalf("saved/loaded baseline = %+v, want %+v", loaded.Baseline, size)
	}

	bad := Plan{Campaign: "fixture", Baseline: &CampaignSize{Production: -1}}
	if Validate(bad) == nil {
		t.Fatal("Validate admitted negative baseline count")
	}
}
