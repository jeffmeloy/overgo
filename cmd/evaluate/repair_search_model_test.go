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

var updateSearch = flag.Bool("update-search", false, "rewrite the search's table from the receipt the data root holds")

// TestOrdinarySearchTableIsItsReceipt reads the search from its export, checks the receipt against its own protocol
// and its audit against its own receipt, and holds the kept table to them. With -update-search it writes the table.
func TestOrdinarySearchTableIsItsReceipt(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	var held presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(presencePath(roots, fmt.Sprintf("-search-%s-wave1", freshWorker[:12])), &held))
	p := held.Reading
	if digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t); digest != held.Receipt {
		t.Fatalf("the search is not the receipt %s", digest)
	}
	testcheck.NoError(t, p.verify(p.Protocol))
	if held.Audit == nil || held.Audit.Rule != auditRule || held.Audit.Reading != held.Receipt {
		t.Fatal("the search is exported without the audit of its verified patches")
	}
	if audit := testcheck.Must(artifact.JSONContent(auditEvidence, *held.Audit))(t); audit.Descriptor.ID != held.AuditReceipt {
		t.Fatalf("the search's audit is not the receipt %s", held.AuditReceipt)
	}
	table := searchTable{Rule: searchRule, Run: &searchBaseline{
		Protocol: p.Protocol, Series: testcheck.Must(artifact.JSONID(artifact.KindProfile, p.Protocol))(t), Receipt: held.Receipt,
		Attempts: len(p.Attempts), Reused: len(p.Reused), Tested: held.CasesTested, Solved: p.Solved, Verdict: p.Verdict, Stages: held.Stages,
		Exposures: held.Exposures, Audit: held.AuditReceipt, Audited: held.Audit.Solves,
	}}
	t.Logf("%d attempts, %d reused, %d tested, %d solved, %d withdrawn, by exposure %v", len(p.Attempts), len(p.Reused), held.CasesTested, p.Solved, len(held.Stages.Withdrawn), held.Exposures)
	const kept = "repair_search.json"
	if *updateSearch {
		testcheck.NoError(t, jsonfile.Write(kept, table, 0644))
	}
	var stands searchTable
	testcheck.NoError(t, jsonfile.DecodeStrict(kept, &stands))
	if !reflect.DeepEqual(stands, table) {
		t.Fatalf("the kept table is not what the receipt holds: %d solved of %d", p.Solved, len(p.Attempts))
	}
}
