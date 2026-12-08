package testevidence

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

// ErrInapplicable marks a required outcome that only declared exclusions answered: the tests it selects stated,
// through testskip.NotApplicable, why they cannot apply where they ran. It is neither a failure nor a pass.
var ErrInapplicable = errors.New("declared inapplicable here")

// RequiredPass says why one go test run's report does not prove what the run requires of the packages its command
// names as ./directory: nil when the run is complete, every test passing or declaring itself inapplicable, and in each
// package a test selected matches passed. RequireComplete names the first test that failed, did not finish or skipped
// without declaring itself inapplicable; PackagePassed is each package's authority, and the observed tests say which
// passed. A package the run never reported, or one in which no selected test passed, is absent, and a same-named test of
// another package lends it nothing. When declared exclusions are all that answered, the refusal wraps ErrInapplicable.
// The gate's lane tests and the re-test's are judged by it alike.
func RequiredPass(report GoTestReport, packages []string, selected func(string) bool) error {
	if err := RequireComplete(report); err != nil {
		return err
	}
	var refused, declared []string
	for _, pkg := range packages {
		at := slices.IndexFunc(report.Executions, func(execution PackageExecution) bool {
			return SamePackage(pkg, execution.Package)
		})
		if at < 0 {
			refused = append(refused, pkg+" is absent: the run reported no such package")
			continue
		}
		name := report.Executions[at].Package
		passed := slices.ContainsFunc(report.TestCosts(), func(test TestExecution) bool {
			return test.Package == name && test.Action == "pass" && selected(test.Name)
		})
		excluded := slices.DeleteFunc(slices.Clone(report.ClassifiedSkipped), func(skipped string) bool {
			test, found := strings.CutPrefix(skipped, name+": ")
			return !found || !selected(test)
		})
		switch {
		case passed && !report.PackagePassed(name):
			refused = append(refused, name+" did not complete a passing run")
		case !passed && len(excluded) > 0:
			declared = append(declared, strings.Join(excluded, ", "))
		case !passed:
			refused = append(refused, name+" is absent: no test the run selected passed there")
		}
	}
	switch {
	case len(refused) > 0:
		return errors.New(strings.Join(refused, "; "))
	case len(declared) > 0:
		return fmt.Errorf("%w: %s", ErrInapplicable, strings.Join(declared, "; "))
	case len(packages) == 0:
		return errors.New("the run names no package it requires")
	}
	return nil
}

// SamePackage is whether the package go test reports as path is the one a command names as pkg (./directory).
func SamePackage(pkg, path string) bool {
	return path == pkg || strings.HasSuffix(path, "/"+strings.TrimPrefix(pkg, "./"))
}
