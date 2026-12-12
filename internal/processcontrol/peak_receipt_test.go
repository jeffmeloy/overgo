package processcontrol

import (
	"bytes"
	"fmt"
	"os"
	"runtime"
	"testing"

	"overgo/internal/testcheck"
)

// peakChildEnvironment, set in a child of this test binary, has it hold peakChildBytes resident and end.
const peakChildEnvironment = "OVERGO_PROCESSCONTROL_PEAK_CHILD"

// peakChildBytes is what the child holds resident: more than a test binary holds of its own.
const peakChildBytes = 32 << 20

// TestAReceiptHoldsItsChildsPeak holds a run's receipt to the most memory its process held resident, as a measured
// child's test reads it: a test measured its child through a start of its own (testprocess.Measure, by exec), which a
// covered run neither named nor read, so its record held its package reach.
func TestAReceiptHoldsItsChildsPeak(t *testing.T) {
	if os.Getenv(peakChildEnvironment) == "1" {
		memory := make([]byte, peakChildBytes)
		for index := 0; index < len(memory); index += os.Getpagesize() {
			memory[index] = byte(index)
		}
		fmt.Printf("resident=%d\n", len(memory))
		runtime.KeepAlive(memory)
		return
	}
	t.Parallel()
	var output bytes.Buffer
	receipt := testcheck.Must(Run(t.Context(), Command{Path: testcheck.Must(os.Executable())(t), Args: []string{"-test.run=^TestAReceiptHoldsItsChildsPeak$"},
		Env: append(os.Environ(), peakChildEnvironment+"=1"), Stdout: &output, Stderr: &output}))(t)
	if receipt.ExitCode != 0 || !bytes.Contains(output.Bytes(), fmt.Appendf(nil, "resident=%d", peakChildBytes)) {
		t.Fatalf("the child ended %d, saying:\n%s", receipt.ExitCode, output.Bytes())
	}
	if receipt.PeakResidentBytes < peakChildBytes || receipt.WallNS <= 0 {
		t.Fatalf("the receipt holds a peak of %d bytes over %d ns; want at least the %d the child held", receipt.PeakResidentBytes, receipt.WallNS, peakChildBytes)
	}
}
