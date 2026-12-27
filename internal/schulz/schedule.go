// Package schulz defines the fixed Newton-Schulz schedule shared by host and device.
package schulz

const (
	// Stage1Iterations counts the aggressive first-stage steps.
	Stage1Iterations = 8
	// Stage2Iterations counts the refining second-stage steps.
	Stage2Iterations = 2
	// FrobeniusGuard is the norm floor for a nonzero matrix.
	FrobeniusGuard = 1e-12
)
