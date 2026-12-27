package dataset

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestDatasetCatalogBindsSourceTermsAndUse(t *testing.T) {
	t.Run("disk and candidate catalog", auditRequiredDirectories)
	t.Run("aliases and conversations", auditRepeatedSources)
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	legacy := filepath.Join(roots.Datasets, "fixture.txt")
	testcheck.NoError(t, os.WriteFile(legacy, []byte("x"), 0600))
	old := testCompiledCatalog(t, legacy)
	testcheck.NoError(t, publishCatalog(ctx, store, old))
	dir := filepath.Join(roots.Datasets, "corpus")
	testcheck.WriteTextFile(t, dir, "record.txt", "abc")
	reg := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "corpus", dir, ""))(t)
	catalog, _, err := ResolveCatalog(ctx, store)
	testcheck.NoError(t, err)
	origin := CatalogSource{Name: "corpus", Dataset: reg.Dataset, Inventory: catalog.Catalog[0].Inventory, Source: "publisher/release", Terms: "reviewed terms", Use: "train", TrainingPermitted: true}
	before, sequence := store.Head()
	audit := func(source CatalogSource) CatalogAudit {
		t.Helper()
		report := testcheck.Must(AuditCatalog(ctx, store, roots.Datasets, []CatalogSource{source}))(t)
		if head, number := store.Head(); head != before || number != sequence {
			t.Fatal("read-only audit moved store head")
		}
		return report
	}
	got := audit(origin)
	if got.Registered != 2 || got.MissingTerms != 1 || got.Files.Unpinned != 1 || got.Files.Verified != 1 || !got.Sources[0].TrainingEvidence || got.Sources[1].TrainingEvidence {
		t.Fatalf("bound and legacy sources: %+v", got)
	}
	legacyClaim := origin
	legacyClaim.Name, legacyClaim.Dataset, legacyClaim.Inventory = "fixture", old.Datasets[0].ID, old.Inventories[0].ID
	if row := audit(legacyClaim).Sources[1]; !row.Bound || row.TrainingEvidence {
		t.Fatalf("credited an inventory without digests: %+v", row)
	}
	if held, found, err := Load(ctx, store, old.Catalog.ID); err != nil || !found || held.ID != old.Catalog.ID {
		t.Fatal("legacy catalog changed", err)
	}
	for _, change := range []func(*CatalogSource){
		func(s *CatalogSource) { s.Terms = "unknown" },
		func(s *CatalogSource) { s.Terms = "do not train" },
		func(s *CatalogSource) { s.Terms = "DO  NOT_TRAIN" },
		func(s *CatalogSource) { s.Source = "" },
		func(s *CatalogSource) { s.Use = "eval" },
		func(s *CatalogSource) { s.TrainingPermitted = false },
		func(s *CatalogSource) { s.TrainingProhibited = true },
		func(s *CatalogSource) { s.Dataset = old.Datasets[0].ID },
		func(s *CatalogSource) { s.Inventory = old.Inventories[0].ID },
	} {
		s := origin
		change(&s)
		if audit(s).Sources[0].TrainingEvidence {
			t.Fatalf("credited %+v", s)
		}
	}
	testcheck.WriteTextFile(t, dir, "record.txt", "xyz")
	testcheck.WriteTextFile(t, dir, "extra.txt", "x")
	if got := audit(origin); got.Files.Changed != 1 || got.Files.Added != 1 || got.Sources[0].TrainingEvidence {
		t.Fatalf("same-size edit and addition: %+v", got)
	}
}

func auditRequiredDirectories(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	root := roots.Datasets
	testcheck.WriteTextFile(t, root, "VidGen/data", "VidGen")
	stale := testCompiledCatalog(t, filepath.Join(root, "VidGen", "data"))
	stale.Locations = nil
	testcheck.NoError(t, publishCatalog(ctx, store, stale))
	for _, path := range []string{"ami-annotations", "librispeech_asr-clean-xet/clean/train.100", "librispeech_asr-clean-xet/clean/train.360", "VidGen_matching"} {
		testcheck.WriteTextFile(t, root, path+"/data", path)
	}
	vidgen := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "VidGen", filepath.Join(root, "VidGen"), ""))(t)
	testcheck.WriteTextFile(t, root, "VidGen/added", "new clip")
	testcheck.WriteTextFile(t, root, "VidGen/.cache/lock", "not data")
	testcheck.WriteTextFile(t, root, "manifest.json", `{"datasets":[{"default_path":"datasets/gone.txt"},{"default_path":"datasets/VidGen/data"},{}]}`)
	report := testcheck.Must(AuditCatalog(ctx, store, root, nil))(t)
	if len(report.Candidates) != 5 || report.CandidateCatalog == nil || report.Registered != 2 || report.Available != 1 || report.Files.Missing != 1 || report.Files.Added != 1 ||
		!report.Manifest.Present || !report.Manifest.Stale || report.Manifest.Entries != 3 || report.Manifest.References != 2 || report.Manifest.Missing != 1 || len(report.Unregistered) != 4 || len(report.MissingRequired) == 0 {
		t.Fatalf("incomplete disk evidence: %+v", report)
	}
	// A real registration in this disposable test store must reproduce the dry run exactly.
	var registered RegisteredDataset
	for _, candidate := range report.Candidates {
		if candidate.Name == "VidGen" && (candidate.Previous == nil || *candidate.Previous != vidgen.Dataset || candidate.Files != 2) {
			t.Fatalf("lost previous version: %+v", candidate)
		}
		registered = testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, candidate.Name, filepath.Join(root, candidate.Path), ""))(t)
		if candidate.Dataset != registered.Dataset {
			t.Fatalf("registration differs: %+v", candidate)
		}
	}
	if registered.Catalog != *report.CandidateCatalog {
		t.Fatal("catalog identity differs from preview")
	}
	after := testcheck.Must(AuditCatalog(ctx, store, root, nil))(t)
	if len(after.Candidates) != 0 || after.MissingTerms != after.Registered || after.Files.Verified != 6 {
		t.Fatalf("repeated audit: %+v", after)
	}
	// A partial checkout must not replace the full registered version.
	testcheck.NoError(t, os.Remove(filepath.Join(root, "VidGen", "data")))
	partial := testcheck.Must(AuditCatalog(ctx, store, root, nil))(t)
	if !slices.Contains(partial.MissingRequired, "VidGen") || len(partial.Candidates) != 0 || partial.CandidateCatalog != nil {
		t.Fatalf("proposed to register a truncated directory: %+v", partial.Candidates)
	}
}

func auditRepeatedSources(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	original, converted := rolePlayPairs[1][0], rolePlayPairs[1][1]
	// A leading assistant is readable for a duplicate audit even though the
	// training grammar would quarantine it. The repeated key counts once.
	const turns = `[{"from":"gpt","value":"hello"},{"from":"human","value":"hi"}]`
	testcheck.WriteTextFile(t, roots.Datasets, "original/records.jsonl", `{"conversations":`+turns+`}`+"\n"+`{"conversations":`+turns+`}`)
	testcheck.WriteTextFile(t, roots.Datasets, "copy/records.json", `[{"conversation":`+turns+`},{"conversation":[{"from":"human","value":"different"}]},{}]`)
	reg := testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, original, filepath.Join(roots.Datasets, "original"), ""))(t)
	testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, converted, filepath.Join(roots.Datasets, "copy"), ""))(t)
	testcheck.Must(RegisterDirectoryDatasetAs(ctx, store, "other", filepath.Join(roots.Datasets, "original"), ""))(t)
	coverage := testcheck.Must(InspectCatalog(ctx, store))(t)
	train := CatalogSource{Name: original, Dataset: reg.Dataset, Inventory: coverage.Entries[0].Entry.Inventory, Source: "publisher", Terms: "known", Use: UseTrain, TrainingPermitted: true}
	eval := train
	eval.Name, eval.Use = "other", UseEval
	got := testcheck.Must(AuditCatalog(ctx, store, roots.Datasets, []CatalogSource{train, eval}))(t)
	if got.Aliases != 1 || got.Files.Verified != 2 || got.Sources[0].TrainingEvidence || got.Sources[1].AliasOf != original || got.Sources[2].Excluded != 1 ||
		len(got.RolePlay) != 1 || got.RolePlay[0].OriginalKeys != 1 || got.RolePlay[0].ConvertedKeys != 2 || got.RolePlay[0].Shared != 1 {
		t.Fatalf("alias or duplicate evidence: %+v", got)
	}
	if _, err := AuditCatalog(ctx, store, roots.Datasets, []CatalogSource{train, train}); err == nil {
		t.Fatal("accepted duplicate declarations")
	}
	train.Use = "unrecognized"
	if _, err := AuditCatalog(ctx, store, roots.Datasets, []CatalogSource{train}); err == nil {
		t.Fatal("accepted unknown role")
	}
}
