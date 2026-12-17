package main

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/compatibility"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type retainedPublicationFixture struct {
	Name          string        `json:"name"`
	Specification string        `json:"specification"`
	Record        artifact.ID   `json:"record"`
	Preserve      []artifact.ID `json:"preserve"`
}

func retainedPublicationFixtures(t *testing.T) []retainedPublicationFixture {
	t.Helper()
	var fixtures []retainedPublicationFixture
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(testcheck.RepoRoot(t), "docs/verification/retained_publications.json"), &fixtures))
	if len(fixtures) == 0 {
		t.Fatal("retained publication denominator is empty")
	}
	names, records := map[string]bool{}, map[artifact.ID]bool{}
	for _, fixture := range fixtures {
		if fixture.Name == "" || names[fixture.Name] || records[fixture.Record] || fixture.Record.Kind() != artifact.KindEvidence || !filepath.IsLocal(fixture.Specification) {
			t.Fatal("retained publication fixture is invalid or duplicated")
		}
		names[fixture.Name], records[fixture.Record] = true, true
		for _, id := range fixture.Preserve {
			if id.Kind() != artifact.KindEvidence {
				t.Fatal("retained predecessor is not evidence")
			}
		}
	}
	return fixtures
}

// TestRetainedModelPublicationRecords holds each retained model publication docs/verification/retained_publications.json
// lists to the record it names (checkRetainedModelPublication).
func TestRetainedModelPublicationRecords(t *testing.T) {
	t.Parallel()
	for _, fixture := range retainedPublicationFixtures(t) {
		t.Run(fixture.Name, func(t *testing.T) { checkRetainedModelPublication(t, fixture) })
	}
}

// checkRetainedModelPublication holds a retained publication's specification to the record it names: the reviewed
// model, name, claims and the records it supersedes bind the record's identity, and dropping, duplicating or changing a
// claim, or its model, commit or evidence, moves it. The model report a reader renders from the checkout holds the
// model once, with each claim at its tier and commit. The publisher, replaying the specification into a store of the
// test's own that holds the identities its claims cite, commits the record once: a second replay appends nothing. The
// records a correction supersedes are the store's, so its replay supersedes one the test publishes for the same model,
// and is refused while that record is absent or binds another model.
func checkRetainedModelPublication(t *testing.T, fixture retainedPublicationFixture) {
	t.Helper()
	root := testcheck.RepoRoot(t)
	path := filepath.Join(root, "docs/verification", fixture.Specification)
	var spec compatibility.Specification
	testcheck.NoError(t, jsonfile.DecodeStrict(path, &spec))
	// Canonical identity freezes the complete reviewed claim set, not JSON layout.
	check := func(spec compatibility.Specification) (runrecord.ModelVerification, error) {
		record, err := runrecord.NewModelVerificationCorrection(spec.Model, spec.Name, spec.Claims, spec.Supersedes)
		if err == nil && record.ID != fixture.Record {
			err = errors.New("publication changed the reviewed model, source, protocol claims or evidence")
		}
		return record, err
	}
	record := testcheck.Must(check(spec))(t)
	for _, mutate := range []func(*compatibility.Specification){
		func(s *compatibility.Specification) { s.Claims = s.Claims[1:] },
		func(s *compatibility.Specification) { s.Claims = append(s.Claims, s.Claims[0]) },
		func(s *compatibility.Specification) {
			s.Model = testutil.ArtifactID(t, artifact.KindModel, "foreign model")
		},
		func(s *compatibility.Specification) {
			s.Claims[0].Commit = strings.Repeat("b", len(s.Claims[0].Commit))
		},
		func(s *compatibility.Specification) {
			s.Claims[0].Evidence = []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, "foreign evidence")}
		},
	} {
		changed := spec
		changed.Claims = slices.Clone(spec.Claims)
		mutate(&changed)
		if _, err := check(changed); err == nil {
			t.Fatal("incomplete, duplicate or changed claim received publication credit")
		}
	}
	// The report a reader renders from these specifications.
	report := renderedModelsReport(t)
	matches := 0
	for _, prototype := range report.Prototypes {
		for _, model := range prototype.Models {
			if model.Model != record.Model.String() {
				continue
			}
			matches++
			for _, claim := range record.Claims {
				if !slices.ContainsFunc(model.Inference, func(c claimRecord) bool {
					return c.Capability == claim.Capability && c.Tier == string(claim.Tier) && c.Commit == claim.Commit
				}) {
					t.Fatalf("report lost or restamped %s", claim.Capability)
				}
			}
		}
	}
	if matches != 1 {
		t.Fatal("report omitted or duplicated the registered model identity")
	}

	// Tiny fixture exercises the real publisher without copying model or response data.
	fixtureRoot := t.TempDir()
	fixtureStore := testcheck.Must(overgodb.Create(fixtureRoot))(t)
	foreign := testutil.ArtifactID(t, artifact.KindModel, "foreign model")
	seed := artifact.Batch{Key: "publication-fixture"}
	seedIDs := []artifact.ID{record.Model, foreign}
	for _, claim := range record.Claims {
		seedIDs = append(seedIDs, claim.Evidence...)
		if claim.Dataset.Valid() {
			seedIDs = append(seedIDs, claim.Dataset)
		}
	}
	slices.SortFunc(seedIDs, artifact.CompareID)
	for _, id := range slices.Compact(seedIDs) {
		seed.Artifacts = append(seed.Artifacts, artifact.Descriptor{ID: id})
	}
	_, err := fixtureStore.Commit(t.Context(), seed)
	replayed, refused := path, map[string]string{}
	if len(spec.Supersedes) != 0 {
		correction := func(name string, model artifact.ID, published bool) string {
			t.Helper()
			prior := testcheck.Must(runrecord.NewModelVerification(model, spec.Name+" ("+name+")", spec.Claims[:1]))(t)
			if published {
				_, committed := fixtureStore.Commit(t.Context(), testcheck.Must(prior.Batch("publication-fixture/"+name))(t))
				err = errors.Join(err, committed)
			}
			corrected := spec
			corrected.Supersedes = []artifact.ID{prior.ID}
			written := filepath.Join(t.TempDir(), name+".json")
			testcheck.NoError(t, os.WriteFile(written, testcheck.Must(json.Marshal(corrected))(t), 0o600))
			return written
		}
		refused["absent from the store"] = correction("absent", record.Model, false)
		refused["of another model"] = correction("foreign", foreign, true)
		replayed = correction("prior", record.Model, true)
	}
	testcheck.NoError(t, errors.Join(err, fixtureStore.Close()))
	for superseded, refusedPath := range refused {
		if err := runRecordVerification(refusedPath, fixtureRoot, io.Discard); err == nil {
			t.Fatalf("a correction superseding a record %s published", superseded)
		}
	}
	head := func() artifact.CommitID {
		t.Helper()
		store := testcheck.Must(overgodb.OpenReadOnly(fixtureRoot))(t)
		defer store.Close()
		id, _ := store.Head()
		return id
	}
	before := head()
	testcheck.NoError(t, runRecordVerification(replayed, fixtureRoot, io.Discard))
	first := head()
	testcheck.NoError(t, runRecordVerification(replayed, fixtureRoot, io.Discard))
	if first == before || head() != first {
		t.Fatal("publication committed nothing, or its exact replay appended another store transaction")
	}
}
