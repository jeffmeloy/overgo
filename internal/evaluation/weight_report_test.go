package evaluation

import (
	"strings"
	"testing"
	"time"
)

// TestWeightAuditReportsTeacherRetentionRankAndServedCost keeps a gain
// on one family from hiding harm or missing observations on the others.
func TestWeightAuditReportsTeacherRetentionRankAndServedCost(t *testing.T) {
	t.Parallel()
	report := WeightComparison{Ranks: [2]int{64, 48}, Device: [2]time.Duration{12 * time.Second, 13 * time.Second}, Peak: [2]uint64{256, 128}}
	report.AddFamily(2, [2][]bool{{false, false}, {true, true}})
	report.AddFamily(1, [2][]bool{{true}, {false}})
	report.AddFamily(1, [2][]bool{nil, {true}})
	text := report.String()
	for _, want := range []string{"teacher rank 64", "compiled rank 48", "1/4 vs 3/4", "3 families", "1 harmed", "1 incomplete", "12s vs 13s", "256 vs 128 bytes"} {
		if !strings.Contains(text, want) {
			t.Fatalf("missing %q in %s", want, text)
		}
	}
}
