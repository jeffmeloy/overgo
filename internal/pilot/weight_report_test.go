// Package pilot_test checks pilot reports through the public evidence format.
package pilot_test

import (
	"encoding/json"
	"strings"
	"testing"

	"overgo/internal/pilot"
	"overgo/internal/testcheck"
)

// TestWeightSummaryKeepsAuditCostsAndDepth checks the
// public presentation independently of the scorer. Two gains cannot hide
// a loss in a different family or authorize a slower candidate.
func TestWeightSummaryKeepsAuditCostsAndDepth(t *testing.T) {
	t.Parallel()
	var report pilot.WeightAudit
	testcheck.NoError(t, json.Unmarshal([]byte(`{
  "ranks":[64,48],
  "depth_signs":{"families":5,"wins":5,"one_sided_tail":0.03125},
  "retention":[
   {"family":"first","questions":2,"accepted":[[false,false],[true,true]]},
   {"family":"second","questions":2,"accepted":[[true,false],[false,false]]},
   {"family":"third","questions":1,"accepted":[[],[true]]}],
  "paired_serving":[{"device_ns":123000000,"peak_upper_bytes":512},{"device_ns":127000000,"peak_upper_bytes":640}],
  "audit":{"device_ns":900000000,"failures":1},"cap_ns":1000000000,
  "decision":"incomplete paired evidence"
 }`), &report))
	type reporter interface{ Summary() string }
	summary, ok := any(report).(reporter)
	if !ok {
		t.Fatal("weight audit lacks an independent comparison of costs, both ranks and retention")
	}
	text := summary.Summary()
	for _, required := range []string{"teacher rank 64", "compiled rank 48", "5 wins, 0 losses, 0 ties, 0 missing", "0.03125", "1/5 vs 3/5", "1 harmed", "1 incomplete", "123ms", "127ms", "512", "640", "900ms of 1s", "failed attempts 1", "incomplete paired evidence"} {
		if !strings.Contains(text, required) {
			t.Fatalf("missing %q in %s", required, text)
		}
	}
}
