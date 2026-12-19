package worklease

import (
	"slices"
	"strings"

	"overgo/internal/textcheck"
)

const (
	// AutomationTextMaxBytes bounds every role, worker and plan identifier field.
	AutomationTextMaxBytes = 2048
	// UnassignedRole selects work without an explicit owner; a dispatch claim never carries it as its worker.
	UnassignedRole = "unassigned"
	// AutomationRoleEnvironment names the lane role a dispatch runs under; a
	// test that applies to one campaign lane reads it here without binding
	// the plan document into its package's inputs.
	AutomationRoleEnvironment = "OVERGO_AUTOMATION_ROLE"
	// AutomationWorkerEnvironment names the session a dispatch claim and a stop are scoped by.
	AutomationWorkerEnvironment = "OVERGO_AUTOMATION_WORKER"
	// AutomationModeEnvironment names the execution mode a driver dispatches under.
	AutomationModeEnvironment = "OVERGO_AUTOMATION_MODE"
)

// sessionEnvironment names the settings that say whose session a command runs for: its lane role, its worker and its
// execution mode.
var sessionEnvironment = []string{AutomationRoleEnvironment, AutomationWorkerEnvironment, AutomationModeEnvironment}

// WithoutSession returns environment without the settings sessionEnvironment names, in any case. A test or a check
// started for a session is given it: what either answers is the tree's, and a session's identity reaching one changed
// the verdict of a fixture that dispatches and the key go test keeps a package's pass under (SQA-923).
func WithoutSession(environment []string) []string {
	return slices.DeleteFunc(slices.Clone(environment), func(entry string) bool {
		name, _, _ := strings.Cut(entry, "=")
		return slices.ContainsFunc(sessionEnvironment, func(setting string) bool { return strings.EqualFold(setting, name) })
	})
}

// ValidAutomationText accepts one bounded single-line field.
func ValidAutomationText(value string) bool {
	return textcheck.Bounded(value, AutomationTextMaxBytes, "\x00\r\n")
}

// ValidPlanID accepts one bounded plan item or step identifier.
func ValidPlanID(value string) bool {
	return textcheck.BoundedToken(value, AutomationTextMaxBytes, "/\\\x00\r\n")
}
