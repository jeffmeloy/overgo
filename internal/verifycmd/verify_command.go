// Package verifycmd parses verification commands and classifies their evidence.
package verifycmd

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

// VerifyCommand is a plan verifier parsed once: its segments in order.
// Execution, dependency discovery, evidence matching and memoisation read
// this form instead of each re-scanning the text, so quoting, flags and file
// guards mean the same thing to all of them.
type VerifyCommand struct {
	Segments []VerifySegment
	// Composite marks a command that pipes, redirects, sequences with ; or
	// ||, substitutes or expands a variable; the shell still runs it, but its
	// segments are no longer a plain && chain a caller can reason about.
	Composite bool
}

// segmentKind names what one verifier segment runs; the zero kind is any
// command that is neither go test nor a file guard.
type segmentKind int

const (
	// SegmentGoTest is one go test invocation.
	SegmentGoTest segmentKind = iota + 1
	// segmentFileGuard is `test -f <path>`.
	segmentFileGuard
)

// VerifySegment is one command of a verifier, words unquoted.
type VerifySegment struct {
	Kind segmentKind
	// Source preserves the original quoting of one command in a plain && chain.
	Source string
	// Env holds leading NAME=value assignments, an `env` prefix included.
	Env []string
	// Fields are the command words after the environment assignments.
	Fields []string
	// Packages, Short and Flags describe a go test invocation; Flags keeps
	// every other flag in order, values attached. Target is the -run
	// selector of a go test or of a wrapper that forwards one.
	Packages []string
	Target   *GoTestTarget
	Short    bool
	Flags    []string
	// Path is a file guard's path.
	Path string
	// testEnd is the byte offset in the command just past `go test`.
	testEnd int
}

// goTestValueFlags are the go test flags whose value may follow as the next
// word. A value flag missing here reads its value as a package, which no
// caller mistakes for one: the memo finds no such package and refuses, and
// evidence matching reads only ./-relative arguments.
var goTestValueFlags = []string{"-bench", "-benchtime", "-C", "-count", "-cpu", "-exec", "-o", "-p", "-parallel", "-run", "-skip", "-tags", "-timeout"}

// ParseVerify parses a verifier. Words split on unquoted whitespace with
// POSIX quoting; segments split on unquoted shell operators. A plain
// verifier is an && chain; any other operator or an expansion marks it
// composite, which callers that must reason exactly refuse.
func ParseVerify(command string) (VerifyCommand, error) {
	words, composite, err := verifyWords(command)
	if err != nil {
		return VerifyCommand{}, err
	}
	parsed := VerifyCommand{Composite: composite}
	start := 0
	var current []verifyWord
	flush := func() error {
		if len(current) == 0 {
			if composite {
				return nil // a redirect or subshell leaves no words of its own
			}
			return errors.New("verifier has an empty command segment")
		}
		segment, err := parseVerifySegment(current)
		if err != nil {
			// In a composite command, which the shell runs whole and no caller reads for cached credit, a segment of
			// assignments alone is the shell's own form: s=$(go run ./cmd/validate -scorecard) runs the command it
			// captures, the next segment (SQA-483: full-measurement/run's check was refused so at its commit, after nine
			// hours of measurement). In a plain && chain an assignment alone exports nothing to what follows, and is
			// refused.
			if composite && assignmentsOnly(current) {
				current = nil
				return nil
			}
			return err
		}
		if !composite {
			segment.Source = strings.TrimSpace(command[start:current[len(current)-1].end])
		}
		parsed.Segments = append(parsed.Segments, segment)
		current = nil
		return nil
	}
	for _, word := range words {
		if word.operator {
			if err := flush(); err != nil {
				return VerifyCommand{}, err
			}
			start = word.end
			continue
		}
		current = append(current, word)
	}
	if err := flush(); err != nil {
		return VerifyCommand{}, err
	}
	return parsed, nil
}

// assignmentsOnly says a segment's words are shell assignments and nothing else, env aside.
func assignmentsOnly(words []verifyWord) bool {
	if len(words) > 0 && words[0].text == "env" {
		words = words[1:]
	}
	return len(words) > 0 && !slices.ContainsFunc(words, func(word verifyWord) bool { return !isAssignment(word.text) })
}

// GoTests returns the go test invocations in order.
func (c VerifyCommand) GoTests() []VerifySegment {
	var tests []VerifySegment
	for _, segment := range c.Segments {
		if segment.Kind == SegmentGoTest {
			tests = append(tests, segment)
		}
	}
	return tests
}

// Targets returns every segment's -run selector in order: each go test
// invocation's and each wrapper's that forwards one.
func (c VerifyCommand) Targets() []*GoTestTarget {
	var targets []*GoTestTarget
	for _, segment := range c.Segments {
		if segment.Target != nil {
			targets = append(targets, segment.Target)
		}
	}
	return targets
}

// CycleTags are the build tags of tests that run real models or external-store
// integrations (modeltest, integration): the single source of truth for the
// tests that read the real data (CycleTagged) and the cycle lanes (SQA-620).
const CycleTags = "modeltest,integration"

// DeviceTag is the build tag of the device tests that build their own inputs (//go:build cudatest), the cuda lane's:
// host `go test ./...` never compiles them (SQA-564).
const DeviceTag = "cudatest"

// CardTags are the build tags whose tests may reach the graphics card: the cycle's (CycleTags) and the device tests'
// (DeviceTag). A check built with one gets the card and its setting (BuildsCardTags): one rule for the landing's card
// turn, the check's environment and the tags vet reads, where a cudatest check had run off the card and been refused
// by its own test (card-check-tags).
const CardTags = CycleTags + "," + DeviceTag

// BuildsCardTags reports whether any go test segment in c passes a build tag
// from CardTags.
func (c VerifyCommand) BuildsCardTags() bool {
	return slices.ContainsFunc(c.Segments, VerifySegment.BuildsCardTags)
}

// BuildsCardTags reports whether this invocation needs a device turn.
func (segment VerifySegment) BuildsCardTags() bool {
	card := strings.Split(CardTags, ",")
	return segment.Kind == SegmentGoTest && slices.ContainsFunc(splitTags(BuildTags(segment.Flags)), func(tag string) bool {
		return slices.Contains(card, tag)
	})
}

// BuildTags collects the build tags supplied to go test, including its
// two-dash spelling and flags whose value is a separate argument.
func BuildTags(arguments []string) string {
	var tags []string
	for index, argument := range arguments {
		if argument == "-args" {
			break
		}
		name, value, attached := strings.Cut(argument, "=")
		if name != "-tags" && name != "--tags" {
			continue
		}
		if !attached && index+1 < len(arguments) {
			value = arguments[index+1]
		}
		tags = append(tags, value)
	}
	return strings.Join(tags, ",")
}

// splitTags splits go's -tags list, written with commas or spaces.
func splitTags(tags string) []string {
	return strings.FieldsFunc(tags, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' })
}

// CycleTagged says a build with tags, go's -tags list, builds a tag of CycleTags: only such a test binary reads the real
// data (dataroot.RealDataTests), and one built without them cannot open the live data root. A verifier's check and a
// run that keeps its tests' results ask it alike (SQA-744).
func CycleTagged(tags string) bool {
	cycle := strings.Split(CycleTags, ",")
	return slices.ContainsFunc(splitTags(tags), func(tag string) bool {
		return slices.Contains(cycle, tag)
	})
}

// Short reports whether any go test invocation runs in short mode.
func (c VerifyCommand) Short() bool {
	return slices.ContainsFunc(c.Segments, func(segment VerifySegment) bool { return segment.Short })
}

// TestExecEnvironment supplies an uncached go test with a launcher that
// assigns each package process its own read log.
const TestExecEnvironment = "OVERGO_VERIFY_TEST_EXEC"

// RunCommand returns command with -json added to every go test invocation
// that lacks it, and -timeout=0 to every one that names no timeout, inserted
// where the parse found each `go test`, so text a segment merely quotes is
// never rewritten. A go test given no timeout ends at Go's ten minutes, and
// inside the machine no clock ends work (no-clocks/own-budgets).
// The second result requests TestExecEnvironment for uncached tests without
// their own launcher.
func (c VerifyCommand) RunCommand(command string) (string, bool) {
	logReads := false
	for _, test := range slices.Backward(c.GoTests()) {
		added := ""
		if !slices.Contains(test.Flags, "-json") {
			added += " -json"
		}
		if !slices.ContainsFunc(test.Flags, func(flag string) bool { return strings.HasPrefix(flag, "-timeout") }) {
			added += " -timeout=0"
		}
		if slices.Contains(test.Flags, "-count=1") && !slices.ContainsFunc(test.Flags, func(flag string) bool { return strings.HasPrefix(flag, "-exec=") }) {
			logReads = true
			added += " -exec=\"$" + TestExecEnvironment + "\""
		}
		command = command[:test.testEnd] + added + command[test.testEnd:]
	}
	return command, logReads
}

type verifyWord struct {
	text     string
	end      int
	operator bool
}

// verifyWords splits command into words and operators, reporting whether
// the command composes anything beyond an && chain.
func verifyWords(command string) (words []verifyWord, composite bool, err error) {
	var word strings.Builder
	inWord := false
	emit := func(end int) {
		if inWord {
			words = append(words, verifyWord{text: word.String(), end: end})
			word.Reset()
			inWord = false
		}
	}
	operator := func(end int) {
		emit(end)
		// Only && chains use source positions. Other operators mark the
		// command composite and keep it in a single shell.
		words = append(words, verifyWord{operator: true, end: end + len("&&")})
	}
	for i := 0; i < len(command); i++ {
		c := command[i]
		switch c {
		case ' ', '\t', '\n':
			emit(i)
		case '\'':
			closing := strings.IndexByte(command[i+1:], '\'')
			if closing < 0 {
				return nil, false, errors.New("verifier has an unbalanced single quote")
			}
			word.WriteString(command[i+1 : i+1+closing])
			inWord, i = true, i+1+closing
		case '"':
			i++
			for ; i < len(command) && command[i] != '"'; i++ {
				composite = composite || expands(command, i)
				if command[i] == '\\' && i+1 < len(command) && strings.IndexByte("$`\"\\\n", command[i+1]) >= 0 {
					i++
				}
				word.WriteByte(command[i])
			}
			if i == len(command) {
				return nil, false, errors.New("verifier has an unbalanced double quote")
			}
			inWord = true
		case '\\':
			if i+1 == len(command) {
				return nil, false, errors.New("verifier ends in a backslash")
			}
			i++
			word.WriteByte(command[i])
			inWord = true
		case '&', '|':
			// && is the plain chain; a single & or |, and ||, compose.
			double := i+1 < len(command) && command[i+1] == c
			composite = composite || c == '|' || !double
			operator(i)
			if double {
				i++
			}
		case ';', '<', '>', '`', '(', ')':
			composite = true
			operator(i)
		case '$':
			composite = composite || expands(command, i)
			word.WriteByte(c)
			inWord = true
		default:
			word.WriteByte(c)
			inWord = true
		}
	}
	emit(len(command))
	return words, composite, nil
}

// parseVerifySegment classifies one segment's words.
func parseVerifySegment(words []verifyWord) (VerifySegment, error) {
	var segment VerifySegment
	if words[0].text == "env" {
		words = words[1:]
	}
	for len(words) > 0 && isAssignment(words[0].text) {
		segment.Env = append(segment.Env, words[0].text)
		words = words[1:]
	}
	for _, word := range words {
		segment.Fields = append(segment.Fields, word.text)
	}
	// A file guard is the three words `test -f <path>`; a go test is its two
	// command words and then its arguments.
	const guardWords, goTestWords = 3, 2
	switch {
	case len(words) == guardWords && words[0].text == "test" && words[1].text == "-f":
		segment.Kind, segment.Path = segmentFileGuard, words[guardWords-1].text
	case len(words) >= goTestWords && words[0].text == "go" && words[1].text == "test":
		segment.Kind, segment.testEnd = SegmentGoTest, words[goTestWords-1].end
		if err := segment.parseGoTest(segment.Fields[goTestWords:]); err != nil {
			return VerifySegment{}, err
		}
	case len(words) == 0:
		return VerifySegment{}, errors.New("verifier segment sets an environment and runs nothing")
	default:
		// A wrapper that forwards -run to its own go test
		// so its selector is the segment's acceptance target.
		for i, field := range segment.Fields {
			value, attached := strings.CutPrefix(field, "-run=")
			if !attached && (field != "-run" || i+1 == len(segment.Fields)) {
				continue
			}
			if !attached {
				value = segment.Fields[i+1]
			}
			target, err := compileGoTestSelector(value)
			if err != nil {
				return VerifySegment{}, err
			}
			segment.Target = target
			break
		}
	}
	return segment, nil
}

// parseGoTest reads a go test invocation's flags and packages.
func (segment *VerifySegment) parseGoTest(arguments []string) error {
	for i := 0; i < len(arguments); i++ {
		argument := arguments[i]
		if argument == "-args" {
			break
		}
		if !strings.HasPrefix(argument, "-") {
			segment.Packages = append(segment.Packages, argument)
			continue
		}
		name, value, attached := strings.Cut(argument, "=")
		if name == "--tags" {
			name = "-tags"
		}
		if !attached && slices.Contains(goTestValueFlags, name) {
			if i+1 == len(arguments) {
				return fmt.Errorf("go test flag %s has no value", name)
			}
			i++
			value, attached = arguments[i], true
		}
		switch {
		case name == "-run":
			if segment.Target != nil {
				return errors.New("go test invocation declares more than one -run selector")
			}
			target, err := compileGoTestSelector(value)
			if err != nil {
				return err
			}
			segment.Target = target
		case name == "-short" && (!attached || value == "true"):
			segment.Short = true
		case attached:
			segment.Flags = append(segment.Flags, name+"="+value)
		default:
			segment.Flags = append(segment.Flags, name)
		}
	}
	return nil
}

// expands reports whether the $ at i starts a shell expansion; a $ before
// anything but a name, a brace or a parenthesis is a literal.
func expands(command string, i int) bool {
	if command[i] != '$' || i+1 == len(command) {
		return false
	}
	next := command[i+1]
	return next == '{' || next == '(' || next == '_' || next >= 'A' && next <= 'Z' || next >= 'a' && next <= 'z'
}

// isAssignment reports a NAME=value word.
func isAssignment(word string) bool {
	name, _, found := strings.Cut(word, "=")
	if !found || name == "" {
		return false
	}
	for i, r := range name {
		if r != '_' && (r < 'A' || r > 'Z') && (r < 'a' || r > 'z') && (i == 0 || r < '0' || r > '9') {
			return false
		}
	}
	return true
}
