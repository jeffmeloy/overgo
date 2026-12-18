package verifycmd

import (
	"fmt"
	"go/token"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
)

// GoTestTarget is one compiled Go -run selector, including subtest paths.
type GoTestTarget struct {
	// Pattern retains the declared selector for diagnostics.
	Pattern string
	// Names lists each required top-level test of an anchored literal selection. General patterns have none.
	Names []string
	paths [][]*regexp.Regexp
}

// GoTestTargets compiles every -run selector of a parsed verifier.
// requireTarget rejects broad or non-Go declarations; false permits
// whole-package evidence.
func GoTestTargets(command string, requireTarget bool) ([]*GoTestTarget, error) {
	parsed, err := ParseVerify(command)
	if err != nil {
		return nil, err
	}
	if requireTarget && len(parsed.GoTests()) == 0 {
		return nil, fmt.Errorf("verifier %q is not a go test command", command)
	}
	targets := parsed.Targets()
	if len(targets) == 0 && requireTarget {
		return nil, fmt.Errorf("go test verifier must declare its acceptance target with -run")
	}
	return targets, nil
}

func compileGoTestSelector(pattern string) (*GoTestTarget, error) {
	target := &GoTestTarget{Pattern: pattern}
	var path []*regexp.Regexp
	start, classes, groups := 0, 0, 0
	for i := 0; i <= len(target.Pattern); i++ {
		separator := byte('|') // Flush the last path at end of input.
		if i < len(target.Pattern) {
			separator = target.Pattern[i]
			switch separator {
			case '\\':
				if i+1 < len(target.Pattern) {
					i++
				}
				continue
			case '[':
				classes++
			case ']':
				// An unmatched closing bracket is a literal in Go patterns.
				if classes > 0 {
					classes--
				}
			case '(':
				if classes == 0 {
					groups++
				}
			case ')':
				if classes == 0 {
					groups--
				}
			}
			if classes != 0 || groups != 0 || separator != '/' && separator != '|' {
				continue
			}
		}
		var normalized strings.Builder
		for _, r := range target.Pattern[start:i] {
			switch {
			case unicode.IsSpace(r):
				normalized.WriteByte('_')
			case !strconv.IsPrint(r):
				quoted := strconv.QuoteRune(r)
				normalized.WriteString(quoted[1 : len(quoted)-1])
			default:
				normalized.WriteRune(r)
			}
		}
		component, err := regexp.Compile(normalized.String())
		if err != nil {
			return nil, fmt.Errorf("compile go test -run target: %w", err)
		}
		path = append(path, component)
		if separator == '|' {
			target.paths = append(target.paths, path)
			path = nil
		}
		start = i + 1
	}
	target.Names = literalTests(target.paths)
	return target, nil
}

// literalTests reads only complete test names, including ^(TestA|TestB)$ and ^TestA$|^TestB$.
// A subtest path or an expression in any branch leaves the whole selector to the usual Go matcher.
func literalTests(paths [][]*regexp.Regexp) []string {
	var names []string
	for _, path := range paths {
		if len(path) != 1 {
			return nil
		}
		pattern, anchored := strings.CutPrefix(path[0].String(), "^")
		body, end := strings.CutSuffix(pattern, "$")
		if !anchored || !end {
			return nil
		}
		if strings.HasPrefix(body, "(") && strings.HasSuffix(body, ")") {
			body = strings.TrimPrefix(body[1:len(body)-1], "?:")
		}
		for name := range strings.SplitSeq(body, "|") {
			if !strings.HasPrefix(name, "Test") || !token.IsIdentifier(name) {
				return nil
			}
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return slices.Compact(names)
}

// RequireNames checks the union of one invocation's packages against its explicit selection.
func (target *GoTestTarget) RequireNames(found map[string]bool) error {
	for _, name := range target.Names {
		if !found[name] {
			return fmt.Errorf("go test -run %q lacks %s", target.Pattern, name)
		}
	}
	return nil
}

// RunsTest says the selector runs the top-level test name, the test itself or any subtest of it, as go test -list
// names tests.
func (target *GoTestTarget) RunsTest(name string) bool {
	return slices.ContainsFunc(target.paths, func(path []*regexp.Regexp) bool { return len(path) > 0 && path[0].MatchString(name) })
}

// MatchString requires a complete selected path; parent discovery is insufficient.
func (target *GoTestTarget) MatchString(name string) bool {
	parts := strings.Split(name, "/")
	for _, path := range target.paths {
		// Go runs partial parents to discover children; they prove no child ran.
		if len(parts) < len(path) {
			continue
		}
		matched := true
		for i, component := range path {
			if !component.MatchString(parts[i]) {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}
