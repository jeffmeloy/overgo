package driver

import (
	"errors"
	"testing"

	"overgo/internal/envsetting"
)

// cudaTestEnvironment is the switch the CUDA lane sets for a test run that may reach the card.
const cudaTestEnvironment = "OVERGO_CUDA_TEST"

// hostTestReach refuses a context to a test run without the CUDA lane's switch
// and keys cached CUDA test passes on IdentityEnvironment so per-test Require
// calls are unnecessary (SQA-564). A program that is no test is not refused.
func hostTestReach() error {
	if !testing.Testing() {
		return nil
	}
	if envsetting.Neutral(cudaTestEnvironment, "admits a test to the card; it changes no result") == "1" {
		// Key go test's cache on the host CUDA driver identity automatically.
		_ = envsetting.Neutral(IdentityEnvironment, "keys Go's test cache on the host CUDA driver identity; it changes no result")
		return nil
	}
	return errors.New("cuda: a test reached the card without " + cudaTestEnvironment + "=1; tag device tests with //go:build cudatest so the CUDA lane runs them under one turn")
}
