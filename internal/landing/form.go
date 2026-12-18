package landing

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/verifycmd"
)

// form reads each landed step's check before any long stage, in seconds whether the check runs on the card or not
// (cheap-first/form): each go test it names is listed, not run (go test -list), in the change, where the packages it
// names together must hold all named tests or a match for a general selector (SQA-610). Whether the check builds without the change is
// the undo run's to find and say, not a refusal here (the owner's review, 2026-11-14).
func (l *landing) form(ctx context.Context) error {
	for _, check := range l.verifiers {
		if err := l.list(ctx, l.stageRoot(), check); err != nil {
			return fmt.Errorf("land: a check cannot run as written: %w: %q", err, check)
		}
	}
	return nil
}

// list lists the tests each go test of check names, in directory, by the check's own environment and build flags,
// refusing when a package does not build or when the named packages taken together hold no test the check runs (SQA-610).
func (l *landing) list(ctx context.Context, directory, check string) error {
	parsed, err := verifycmd.ParseVerify(check)
	if err != nil {
		return err
	}
	for _, segment := range parsed.GoTests() {
		flags := slices.DeleteFunc(slices.Clone(segment.Flags), func(flag string) bool { return flag == "-json" })
		matched := map[string]bool{}
		for _, named := range segment.Packages {
			listed, err := l.runIn(ctx, directory, append(gitauthority.RepositoryEnvironment(), segment.Env...), "go",
				slices.Concat([]string{"test", "-list", "."}, flags, []string{named})...)
			if err != nil {
				return fmt.Errorf("%s does not build: %w", named, err)
			}
			for line := range strings.Lines(listed) {
				name := strings.TrimSpace(line)
				if strings.HasPrefix(name, "Test") && (segment.Target == nil || segment.Target.RunsTest(name)) {
					matched[name] = true
				}
			}
		}
		if len(matched) == 0 {
			return fmt.Errorf("%s holds no test it runs", strings.Join(segment.Packages, " "))
		}
		if segment.Target != nil {
			if err := segment.Target.RequireNames(matched); err != nil {
				return err
			}
		}
	}
	return nil
}
