package modelrecipe

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/model"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Catalog identity pins registered policies and their typed provenance.
const profileCatalogSemanticDigest = "02e0e41d3fdba1ac38cfecd89a49ac669928fbc93e76d9155250ed19319937bf"
const architectureProfileFactDigest = "9832d4e14151392c503387c241cbf16f907350cbb98555ff55b606beb5120049"
const architectureProfileFactSchemaDigest = "6858f6b27658ee0b9e245c929dca0a557da11e1f44a7b462c034e215ed1521a6"

const unsupportedProfilePolicyValue = ^uint8(0)

// seedProfileDocuments are the profile documents of every architecture this build registers, in the registry's order;
// each names its architecture as the registry does.
func seedProfileDocuments(t *testing.T) []ProfileDocument {
	t.Helper()
	names := model.SupportedArchitectures()
	documents := make([]ProfileDocument, len(names))
	for index, name := range names {
		profile, ok := model.LookupArchitecture(name)
		if !ok {
			t.Fatalf("registered architecture %q is absent", name)
		}
		documents[index] = testcheck.Must(NewProfileDocument(profile))(t)
		if documents[index].Architecture != name || documents[index].Policy.Name != name {
			t.Fatalf("profile[%d] names %q, the registry %q", index, documents[index].Architecture, name)
		}
	}
	return documents
}

func TestRegisteredProfileDocumentsRoundTrip(t *testing.T) {
	documents := seedProfileDocuments(t)
	if len(documents) != len(model.SupportedArchitectures()) {
		t.Fatalf("documents = %d", len(documents))
	}
	for _, document := range documents {
		content, err := document.Content()
		if err != nil {
			t.Fatalf("%s: %v", document.Architecture, err)
		}
		parsed, err := ParseProfileDocument(content)
		if err != nil {
			t.Fatalf("%s: %v", document.Architecture, err)
		}
		if parsed.ID != document.ID || !reflect.DeepEqual(parsed.Policy, document.Policy) ||
			!reflect.DeepEqual(parsed.Provenance, document.Provenance) {
			t.Fatalf("%s: profile round trip drifted", document.Architecture)
		}
	}
}

func TestProfileProvenanceHasExactTypedCoverage(t *testing.T) {
	profile, _ := model.LookupArchitecture("llama")
	base := testcheck.Must(CatalogProfileProvenance(profile))(t)
	derivation := testcheck.Must(NewCatalogProfileDerivation(profile))(t)
	for _, item := range base {
		if item.DerivationID != derivation.ID {
			t.Fatalf("wrong catalog derivation for %s", item.Fact)
		}
	}
	digest := sha256.New()
	for _, spec := range architectureProfileFactSpecs() {
		fmt.Fprintln(digest, spec.Fact)
	}
	if got := fmt.Sprintf("%x", digest.Sum(nil)); got != architectureProfileFactDigest {
		t.Fatalf("profile fact digest = %s", got)
	}
	schema := testcheck.Must(json.Marshal(architectureProfileFactSpecs()))(t)
	if got := fmt.Sprintf("%x", sha256.Sum256(schema)); got != architectureProfileFactSchemaDigest {
		t.Fatalf("profile fact schema digest = %s", got)
	}
	first := testcheck.Must(NewProfileDocumentWithProvenance(profile, base))(t)
	changed := slices.Clone(base)
	changed[0].Origin = ProfileFactExternal
	changed[0].SourceField = "parity.fixture"
	second := testcheck.Must(NewProfileDocumentWithProvenance(profile, changed))(t)
	if first.ID == second.ID {
		t.Fatal("provenance-only change did not affect profile identity")
	}
	if _, err := NewProfileDocumentWithProvenance(profile, base[:len(base)-1]); err == nil {
		t.Fatal("incomplete profile provenance accepted")
	}
	invalid := slices.Clone(base)
	invalid[0].SourceField = ""
	if _, err := NewProfileDocumentWithProvenance(profile, invalid); err == nil {
		t.Fatal("profile provenance without source accepted")
	}
}

func TestProfileDocumentRejectsInvalidPolicy(t *testing.T) {
	profile, _ := model.LookupArchitecture("llama")
	profile.Forward = model.ForwardProgram{Operation: model.ForwardOperation(unsupportedProfilePolicyValue)}
	if _, err := NewProfileDocument(profile); err == nil {
		t.Fatal("invalid profile document accepted")
	}
	content := testcheck.Must(json.Marshal(profileBody{
		Version: ProfileVersion, Architecture: profile.Name, Policy: profile,
	}))(t)
	if _, err := ParseProfileDocument(content); err == nil {
		t.Fatal("invalid serialized profile accepted")
	}
}

func TestRegisteredProfileSemanticDigest(t *testing.T) {
	documents := seedProfileDocuments(t)
	digest := sha256.New()
	for _, document := range documents {
		fmt.Fprintln(digest, document.ID)
	}
	if got := fmt.Sprintf("%x", digest.Sum(nil)); got != profileCatalogSemanticDigest {
		t.Fatalf("profile catalog digest = %s", got)
	}
}

func TestLoadProfileRequiresStoredDerivationLineage(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	profile, _ := model.LookupArchitecture("llama")
	document := testcheck.Must(NewProfileDocument(profile))(t)
	content := testcheck.Must(profileContent(document))(t)
	batch := testcheck.Must(artifact.NewDocumentBatch(
		"fixture/profile/unbound",
		[]artifact.Content{content},
		nil,
		nil,
	))(t)
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		t.Fatal(err)
	}
	if _, err := loadProfile(ctx, store, document.ID); err == nil {
		t.Fatal("profile without derivation lineage loaded")
	}
}

func TestProfilePublicationRequiresExternalDerivation(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	profile, _ := model.LookupArchitecture("llama")
	provenance := testcheck.Must(CatalogProfileProvenance(profile))(t)
	externalID := testutil.ArtifactID(t, artifact.KindEvidence, "external-derivation")
	for index := range provenance {
		provenance[index].Origin = ProfileFactExternal
		provenance[index].SourceField = "external.profile"
		provenance[index].DerivationID = externalID
	}
	document := testcheck.Must(NewProfileDocumentWithProvenance(profile, provenance))(t)
	contents, lineage, err := ProfilePublicationFacts(document)
	testcheck.NoError(t, err)
	batch := testcheck.Must(artifact.NewDocumentBatch("fixture/catalog/external", contents, lineage, nil))(t)
	if _, err := artifact.CommitBatch(ctx, store, batch); err == nil {
		t.Fatal("profile with absent external derivation committed")
	}
}

func TestProfileDocumentRejectsNonCanonicalContent(t *testing.T) {
	profile, _ := model.LookupArchitecture("llama")
	document := testcheck.Must(NewProfileDocument(profile))(t)
	content := testcheck.Must(document.Content())(t)
	content = append(content[:len(content)-1], []byte(",\"extra\":true}")...)
	if _, err := ParseProfileDocument(content); err == nil {
		t.Fatal("unknown profile field accepted")
	}
}
