package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

const declaredManuals = `{"manuals":[{"version":1,"name":"repo.search",` +
	`"description":"Search the repository for a pattern.","effect":"inspection",` +
	`"arguments":[{"name":"pattern","kind":"string","required":true}],` +
	`"transport":{"kind":"builtin"}},{"version":1,"name":"go.os",` +
	`"description":"Report the Go host operating system.","effect":"inspection",` +
	`"transport":{"kind":"argv","program":"go","args":["env","GOOS"]}}]}`

func setTempDataRoot(t *testing.T) dataroot.Roots {
	t.Helper()
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Store, 0o755))
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	return roots
}

func TestAgentToolPublishInspectResolve(t *testing.T) {
	setTempDataRoot(t)
	manuals := filepath.Join(t.TempDir(), "manuals.json")
	testcheck.NoError(t, os.WriteFile(manuals, []byte(declaredManuals), 0o600))
	var published bytes.Buffer
	if err := run([]string{"-manuals", manuals}, &published); err == nil {
		t.Fatal("argv manual published without an allowlist entry")
	}
	testcheck.NoError(t, run([]string{"-manuals", manuals, "-argv-allow", "go"}, &published))
	if !strings.Contains(published.String(), "registered=4 published=4 changed=true") {
		t.Fatalf("publish output = %q", published.String())
	}
	var inspected bytes.Buffer
	testcheck.NoError(t, run([]string{"-manuals", manuals, "-argv-allow", "go", "-inspect"}, &inspected))
	if !strings.Contains(inspected.String(), "complete=true") {
		t.Fatalf("inspect output = %q", inspected.String())
	}
	var resolved bytes.Buffer
	testcheck.NoError(t, run([]string{"-resolve", "repo.search"}, &resolved))
	if !strings.Contains(resolved.String(), `"repo.search"`) {
		t.Fatalf("resolve output = %q", resolved.String())
	}
	if err := run([]string{"-resolve", "repo.absent"}, &resolved); err == nil {
		t.Fatal("unregistered tool resolved")
	}
}

func TestAgentToolInvokesStandardBuiltin(t *testing.T) {
	roots := setTempDataRoot(t)
	var published bytes.Buffer
	testcheck.NoError(t, run([]string{"-manuals", ""}, &published))
	var invoked bytes.Buffer
	testcheck.NoError(t, run([]string{"-invoke", "store.head"}, &invoked))
	if !strings.Contains(invoked.String(), `"sequence"`) {
		t.Fatalf("invoke output = %q", invoked.String())
	}
	testcheck.NoError(t, run([]string{"-invoke", "store.alias", "-arguments", `{"name":"tool.registered.store.head"}`}, &invoked))
	t.Run("research grant", func(t *testing.T) {
		db := testcheck.Must(overgodb.Open(roots.Store))(t)
		report := testcheck.Must(curation.SearchDocuments(t.Context(), db, curation.SearchRequest{
			Documents: []dataset.SearchDocument{{Name: "report", Title: "Slides", Passages: []dataset.Passage{{Label: "cover", Page: 1, Text: "Annual review"}}}},
			Queries:   []string{"review"},
		}))(t)
		testcheck.NoError(t, db.Close())
		p := agenttool.ResearchProtocol{Corpus: report.Corpus, Index: report.Index, Context: 1024, Prompt: 128, Answer: 128, Calls: 2}
		path := filepath.Join(t.TempDir(), "protocol.json")
		save := func() { testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(p))(t), 0600)) }
		save()
		testcheck.NoError(t, run([]string{"-research", path}, &published))
		args := []string{"-research", path, "-invoke", "search", "-arguments", `{"query":"review"}`}
		invoked.Reset()
		testcheck.NoError(t, run(args, &invoked))
		if !strings.Contains(invoked.String(), "local://"+report.Sources["report"][0].Revision.DigestHex()) {
			t.Fatal(invoked.String())
		}
		p.View = true
		save()
		if err := run(args, &invoked); err == nil {
			t.Fatal("changed permissions reused a published grant")
		}
	})
}

func TestAgentToolCompilesOpenAPICandidatesWithoutRepository(t *testing.T) {
	document := filepath.Join(t.TempDir(), "openapi.json")
	source := `{"openapi":"3.1.0","info":{"title":"Probe","version":"1"},"paths":{"/probe":{"post":{"operationId":"remote.probe","summary":"Probe remote state.","x-overgo-effect":"inspection","responses":{"200":{"description":"ok"}},"requestBody":{"required":true,"content":{"application/json":{"schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}}}}}}`
	testcheck.NoError(t, os.WriteFile(document, []byte(source), 0o600))
	var output bytes.Buffer
	testcheck.NoError(t, run([]string{"-openapi", document, "-base-url", "https://api.example.test/v1"}, &output))
	if !strings.Contains(output.String(), `"source": "file:sha256:`) ||
		!strings.Contains(output.String(), `"name": "remote.probe"`) {
		t.Fatalf("candidate output = %q", output.String())
	}
}

func TestAgentToolStagesVerifiesAndActivatesOpenAPI(t *testing.T) {
	setTempDataRoot(t)
	document := filepath.Join(t.TempDir(), "openapi.json")
	source := `{"openapi":"3.1.0","info":{"title":"Probe","version":"1"},"paths":{"/probe":{"post":{"operationId":"remote.probe","summary":"Probe remote state.","x-overgo-effect":"inspection","responses":{"200":{"description":"ok"}},"requestBody":{"required":true,"content":{"application/json":{"schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}}}}}}`
	testcheck.NoError(t, os.WriteFile(document, []byte(source), 0o600))
	var staged bytes.Buffer
	testcheck.NoError(t, run([]string{
		"-openapi", document, "-base-url", "https://api.example.test/v1", "-stage",
	}, &staged))
	var staging struct {
		CandidateID string `json:"candidate_id"`
	}
	if err := json.Unmarshal(staged.Bytes(), &staging); err != nil || staging.CandidateID == "" {
		t.Fatalf("staging = %q, %v", staged.String(), err)
	}
	var verified bytes.Buffer
	testcheck.NoError(t, run([]string{"-verify-candidate", staging.CandidateID}, &verified))
	var verification struct {
		EvidenceID string `json:"evidence_id"`
	}
	if err := json.Unmarshal(verified.Bytes(), &verification); err != nil || verification.EvidenceID == "" {
		t.Fatalf("verification = %q, %v", verified.String(), err)
	}
	var activated bytes.Buffer
	testcheck.NoError(t, run([]string{
		"-activate-candidate", staging.CandidateID, "-verification", verification.EvidenceID,
	}, &activated))
	if !strings.Contains(activated.String(), `"complete": true`) {
		t.Fatalf("activation = %q", activated.String())
	}
	var resolved bytes.Buffer
	testcheck.NoError(t, run([]string{"-resolve", "remote.probe"}, &resolved))
}
