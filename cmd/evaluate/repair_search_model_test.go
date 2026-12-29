//go:build modeltest

package main

import (
	"flag"
	"fmt"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

var updateSearch = flag.Bool("update-search", false, "rewrite a panel run's table from the receipt the data root holds")

// checkedPanelExport verifies both the worker receipt and its matching audit.
func checkedPanelExport(t *testing.T, name string) presenceExport {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	var held presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(presencePath(roots, fmt.Sprintf("-%s-%s-wave1", name, freshWorker[:12])), &held))
	p := held.Reading
	if digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t); digest != held.Receipt {
		t.Fatalf("the %s run is not the receipt %s", name, digest)
	}
	testcheck.NoError(t, p.verify(p.Protocol))
	if held.Audit == nil || held.Audit.Rule != auditRule || held.Audit.Reading != held.Receipt {
		t.Fatalf("the %s run is exported without the audit of its verified patches", name)
	}
	if audit := testcheck.Must(artifact.JSONContent(auditEvidence, *held.Audit))(t); audit.Descriptor.ID != held.AuditReceipt {
		t.Fatalf("the %s run's audit is not the receipt %s", name, held.AuditReceipt)
	}
	t.Logf("%s: %d attempts, %d reused, %d tested, %d solved, %d withdrawn, by exposure %v", name, len(p.Attempts), len(p.Reused), held.CasesTested, p.Solved, len(held.Stages.Withdrawn), held.Exposures)
	return held
}

func panelBaseline(t *testing.T, name string) *searchBaseline {
	t.Helper()
	held := checkedPanelExport(t, name)
	p := held.Reading
	return &searchBaseline{
		Protocol: p.Protocol, Series: testcheck.Must(artifact.JSONID(artifact.KindProfile, p.Protocol))(t), Receipt: held.Receipt,
		Attempts: len(p.Attempts), Reused: len(p.Reused), Tested: held.CasesTested, Solved: p.Solved, Verdict: p.Verdict, Stages: held.Stages,
		Exposures: held.Exposures, Audit: held.AuditReceipt, Audited: held.Audit.Solves,
	}
}

// TestOrdinarySearchTableIsItsReceipt holds the kept table of the search to its export. With -update-search it
// writes the table.
func TestOrdinarySearchTableIsItsReceipt(t *testing.T) {
	table := searchTable{Rule: searchRule, Run: panelBaseline(t, "search")}
	const kept = "repair_search.json"
	if *updateSearch {
		testcheck.NoError(t, jsonfile.Write(kept, table, 0644))
	}
	var stands searchTable
	testcheck.NoError(t, jsonfile.DecodeStrict(kept, &stands))
	if !reflect.DeepEqual(stands, table) {
		t.Fatalf("the kept table is not what the receipt holds: %d solved of %d", table.Run.Solved, table.Run.Attempts)
	}
}

// TestScopedRunTableIsItsReceipt holds the run each scope table keeps to its export. With -update-search it writes
// the run into the table beside the scopes it was read under.
func TestScopedRunTableIsItsReceipt(t *testing.T) {
	for name, kept := range map[string]string{"scoped": "repair_scope.json", "named": "repair_reach.json"} {
		run := panelBaseline(t, name)
		var stands scopeDocument
		testcheck.NoError(t, jsonfile.DecodeStrict(kept, &stands))
		if *updateSearch {
			stands.Run = run
			testcheck.NoError(t, jsonfile.Write(kept, stands, 0644))
		}
		if !reflect.DeepEqual(stands.Run, run) {
			t.Fatalf("the kept %s run is not what the receipt holds: %d solved of %d", name, run.Solved, run.Attempts)
		}
	}
}
