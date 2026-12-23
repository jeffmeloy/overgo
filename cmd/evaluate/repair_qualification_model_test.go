//go:build modeltest

package main

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

var updateQualification = flag.Bool("update-qualification", false, "rewrite the worker qualification's table from the receipts the data root holds")

// TestWorkerQualificationTableIsItsReceipts reads each fresh stage the worker ran from its export, checks the
// receipt against its own protocol, and holds the kept table to them. With -update-qualification it writes the table.
func TestWorkerQualificationTableIsItsReceipts(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	table := workerQualification{Rule: qualificationRule}
	for stage := 1; ; stage++ {
		var held presenceExport
		err := jsonfile.DecodeStrict(presencePath(roots, fmt.Sprintf("-qualification-%s-stage%d", freshWorker[:12], stage)), &held)
		if errors.Is(err, fs.ErrNotExist) {
			break
		}
		testcheck.NoError(t, err)
		p := held.Reading
		if digest := testcheck.Must(artifact.JSONID(artifact.KindEvidence, p))(t); digest != held.Receipt {
			t.Fatalf("stage %d is not the receipt %s", stage, digest)
		}
		testcheck.NoError(t, p.verify(p.Protocol))
		// A complete stage is exported with its audit. Running the stage's command again audits one exported without.
		if held.Audit == nil || held.Audit.Rule != auditRule || held.Audit.Reading != held.Receipt {
			t.Fatalf("stage %d is exported without the audit of its verified patches", stage)
		}
		contract := testcheck.Must(artifact.JSONContent(auditEvidence, *held.Audit))(t)
		if contract.Descriptor.ID != held.AuditReceipt {
			t.Fatalf("stage %d's audit is not the receipt %s", stage, held.AuditReceipt)
		}
		table.Runs = append(table.Runs, qualificationRun{
			Stage: stage, Protocol: p.Protocol, Series: testcheck.Must(artifact.JSONID(artifact.KindProfile, p.Protocol))(t), Receipt: held.Receipt,
			Attempts: len(p.Attempts), Tested: held.CasesTested, Solved: p.Solved, Verdict: p.Verdict, Stages: held.Stages,
			Audit: held.AuditReceipt, Audited: held.Audit.Solves,
		})
		t.Logf("stage %d: %d tested, %d solved and %d credited of %d, %s", stage, held.CasesTested, p.Solved, p.Solved-len(held.Stages.Withdrawn), len(p.Attempts), held.Receipt)
	}
	table.Verdict = table.verdict()
	const kept = "repair_qualification.json"
	if *updateQualification {
		testcheck.NoError(t, jsonfile.Write(kept, table, 0644))
	}
	var held workerQualification
	testcheck.NoError(t, jsonfile.DecodeStrict(kept, &held))
	if !reflect.DeepEqual(held, table) {
		t.Fatalf("the kept table is not what the receipts hold, which say %q", table.Verdict)
	}
}
