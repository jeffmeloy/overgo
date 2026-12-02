package landing

import (
	"slices"
	"testing"
)

// TestAStepsCheckRunsBeforeTheLanes holds a landing to running a cheap CPU step
// check before invariants, test, and lanes, while ordering a card-bound step
// check after invariants and test (and before lanes) so source-rule or test
// failures never burn a multi-minute model run (SQA-601).
func TestAStepsCheckRunsBeforeTheLanes(t *testing.T) {
	t.Parallel()
	order := func(verifiers ...string) []string {
		var names []string
		for _, check := range (&landing{verifiers: verifiers}).checks() {
			names = append(names, check.name)
		}
		return names
	}
	cpuStages := order("go test ./internal/devicebudget -count=1 -run '^TestADeclaredDeviceBudgetBoundsWhatACardWould$'")
	if verify := slices.Index(cpuStages, "verify"); verify < 0 || verify > slices.Index(cpuStages, "invariants") || verify > slices.Index(cpuStages, "test") || verify > slices.Index(cpuStages, "lanes") {
		t.Errorf("CPU check stages = %v; want verify before invariants, test, and lanes", cpuStages)
	}
	cardStages := order("OVERGO_CUDA_TEST=1 OVERGO_DATA_ROOT=C:/data go test -tags modeltest ./cmd/loop -count=1 -run '^TestTheLocalWorkerLandsStepsUnaided$' -timeout 120m")
	if verify := slices.Index(cardStages, "verify"); verify < slices.Index(cardStages, "invariants") || verify < slices.Index(cardStages, "test") || verify > slices.Index(cardStages, "lanes") {
		t.Errorf("card-bound check stages = %v; want invariants and test before verify, and verify before lanes", cardStages)
	}
}
