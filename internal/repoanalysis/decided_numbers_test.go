package repoanalysis

import (
	"context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/constant"
	"go/parser"
	"go/token"
	"go/types"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/decided"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// decidedDir is the package of the numbers the owner decides. Each constant there cites, in its comment, the decision
// it is and the landing that recorded the decision's answer ("decided <decision> at <commit>"): an answered decision
// leaves the plan at the next landing, which records its question and answer in its message (landing's plan section).
const decidedDir = "internal/decided"

// decidedCitation opens the comment line by which a decided constant names its decision and the landing recording it.
const decidedCitation = "decided"

// decidedNumber is a constant of the decided package: its name, its value, and the decision and landing it cites, none
// where it cites none.
type decidedNumber struct {
	file             string
	line             int
	name             string
	value            constant.Value
	decision, commit string
}

// decidedCitationOf reads a decided constant's comment for its citation: the decision and the commit of the line
// "decided <decision> at <commit>", and false where no line is one.
func decidedCitationOf(groups ...*ast.CommentGroup) (decision, commit string, cited bool) {
	for _, group := range groups {
		if group == nil {
			continue
		}
		for line := range strings.Lines(group.Text()) {
			if words := strings.Fields(line); len(words) == 4 && words[0] == decidedCitation && words[2] == "at" {
				return words[1], words[3], true
			}
		}
	}
	return "", "", false
}

// decidedNumbers reads the snapshot's decided package: each package-level numeric constant of its code, its value as the
// compiler reads it, and its citation.
func decidedNumbers(snapshot gosyntax.Snapshot) ([]decidedNumber, error) {
	fset := token.NewFileSet()
	var files []*ast.File
	for _, file := range snapshot.Files {
		if file.Test || path.Dir(file.Path) != decidedDir {
			continue
		}
		parsed, err := parser.ParseFile(fset, file.Path, file.Data, parser.ParseComments)
		if err != nil {
			return nil, fmt.Errorf("decided numbers: parse %s: %w", file.Path, err)
		}
		files = append(files, parsed)
	}
	if len(files) == 0 {
		return nil, nil
	}
	// The constants alone are checked, gathered into one file: a decided number is a constant expression, and the
	// package's readers of decisions import what its constants need not.
	constants := &ast.File{Name: ast.NewIdent(path.Base(decidedDir))}
	for _, file := range files {
		for _, declaration := range file.Decls {
			if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && general.Tok == token.CONST {
				constants.Decls = append(constants.Decls, general)
			}
		}
	}
	info := &types.Info{Defs: map[*ast.Ident]types.Object{}}
	if _, err := (&types.Config{}).Check(decidedDir, fset, []*ast.File{constants}, info); err != nil {
		return nil, fmt.Errorf("decided numbers: check %s: %w", decidedDir, err)
	}
	var numbers []decidedNumber
	for _, file := range files {
		for _, declaration := range file.Decls {
			general, isGeneral := declaration.(*ast.GenDecl)
			if !isGeneral || general.Tok != token.CONST {
				continue
			}
			for _, spec := range general.Specs {
				value := spec.(*ast.ValueSpec)
				groups := []*ast.CommentGroup{value.Doc, value.Comment}
				if len(general.Specs) == 1 {
					groups = append(groups, general.Doc)
				}
				decision, commit, _ := decidedCitationOf(groups...)
				for _, name := range value.Names {
					// A decided number is a number: the package's string and boolean constants are no decision's answer.
					declared, isConstant := info.Defs[name].(*types.Const)
					if !isConstant || name.Name == "_" || declared.Val().Kind() != constant.Int && declared.Val().Kind() != constant.Float {
						continue
					}
					position := fset.Position(name.Pos())
					numbers = append(numbers, decidedNumber{
						file: filepath.ToSlash(position.Filename), line: position.Line, name: name.Name, value: declared.Val(),
						decision: decision, commit: commit,
					})
				}
			}
		}
	}
	return numbers, nil
}

// decisionID is the decision a constant of name is: its name in lower case, a hyphen before each word (FalseGain is
// false-gain). A constant that cites another decision is a number renamed, which a decision about something else
// happens to state.
func decisionID(name string) string {
	runes := []rune(name)
	var id strings.Builder
	for index, letter := range runes {
		if index > 0 && unicode.IsUpper(letter) && (!unicode.IsUpper(runes[index-1]) || index+1 < len(runes) && unicode.IsLower(runes[index+1])) {
			id.WriteByte('-')
		}
		id.WriteRune(unicode.ToLower(letter))
	}
	return id.String()
}

// answerUnits are the units an owner's answer may state a number in, by what each multiplies the number by.
var answerUnits = map[string]constant.Value{
	"%":   constant.MakeFromLiteral("0.01", token.FLOAT, 0),
	"KiB": constant.MakeInt64(1 << 10), "MiB": constant.MakeInt64(1 << 20), "GiB": constant.MakeInt64(1 << 30),
	"kB": constant.MakeInt64(1e3), "KB": constant.MakeInt64(1e3), "MB": constant.MakeInt64(1e6), "GB": constant.MakeInt64(1e9),
	"kpx": constant.MakeInt64(1e3), "Mpx": constant.MakeInt64(1e6),
}

// stated are the numbers an answer states: each decimal number in its words, as written and multiplied by the unit
// that follows it, where one does (answerUnits).
func stated(answer string) []constant.Value {
	digit := func(at int) bool { return at < len(answer) && answer[at] >= '0' && answer[at] <= '9' }
	var values []constant.Value
	for at := 0; at < len(answer); {
		if !digit(at) && (answer[at] != '.' || !digit(at+1)) {
			at++
			continue
		}
		end := at
		for end < len(answer) && (digit(end) || answer[end] == '_' || (answer[end] == '.' || answer[end] == ',') && digit(end+1)) {
			end++
		}
		if end+1 < len(answer) && (answer[end] == 'e' || answer[end] == 'E') && (digit(end+1) || (answer[end+1] == '-' || answer[end+1] == '+') && digit(end+2)) {
			end += 2
			for digit(end) {
				end++
			}
		}
		value := constant.MakeFromLiteral(strings.ReplaceAll(answer[at:end], ",", ""), token.FLOAT, 0)
		unit := strings.TrimLeft(answer[end:], " ")
		unit = unit[:len(unit)-len(strings.TrimLeftFunc(unit, func(letter rune) bool { return unicode.IsLetter(letter) || letter == '%' }))]
		if value.Kind() != constant.Unknown {
			values = append(values, value)
			if factor, known := answerUnits[unit]; known {
				values = append(values, constant.BinaryOp(value, token.MUL, factor))
			}
		}
		at = end
	}
	return values
}

// decidedRefusals are the decided constants the repository at repo does not hold to their owner's answer: one that
// cites no decision, one that cites a decision other than its own (decisionID), and one whose cited landing does not
// record an answer to its decision (decided.RecordedAnswer) or records one that states no number equal to its value.
func decidedRefusals(ctx context.Context, repo string, numbers []decidedNumber) ([]string, error) {
	var refused []string
	for _, number := range numbers {
		where := fmt.Sprintf("%s:%d: decided constant %s", number.file, number.line, number.name)
		switch {
		case number.decision == "":
			refused = append(refused, where+" cites no decision: say \""+decidedCitation+" <decision> at <landing>\" in its comment, the landing that records the owner's answer")
			continue
		case number.decision != decisionID(number.name):
			refused = append(refused, fmt.Sprintf("%s cites decision %s, which is not its own (%s): a decided number is the answer to the decision it names", where, number.decision, decisionID(number.name)))
			continue
		}
		question, answer, err := decided.RecordedAnswer(ctx, repo, number.commit, number.decision)
		if err != nil {
			if ctx.Err() != nil {
				return nil, err
			}
			refused = append(refused, where+" "+err.Error())
			continue
		}
		if !slices.ContainsFunc(stated(answer), func(value constant.Value) bool { return constant.Compare(value, token.EQL, number.value) }) {
			refused = append(refused, fmt.Sprintf("%s is %s, which the answer to %q states nowhere: %q", where, number.value.ExactString(), question, answer))
		}
	}
	return refused, nil
}

// decidedFixture is the decided package of the lifecycle fixture, its citations naming the landing at commit.
func decidedFixture(landing, asked string) string {
	return `package decided

// FixtureGain is the false-gain level a gain is admitted at.
//
// decided fixture-gain at ` + landing + `
const FixtureGain = 0.05

// RequestBytes bounds a request's media.
//
// decided request-bytes at ` + landing + `
const RequestBytes = 24 << 20

// Mismatched states a value its decision did not answer.
//
// decided mismatched at ` + landing + `
const Mismatched = 0.01

// OtherGain cites another constant's decision, whose answer happens to state its value.
//
// decided fixture-gain at ` + landing + `
const OtherGain = 0.05

// Uncited cites nothing.
const Uncited = 0.2

// Unanswered cites the commit that asked its decision, which records no answer to it.
//
// decided unanswered at ` + asked + `
const Unanswered = 3
`
}

// decidedProbe reads the fixture's decided numbers at places that decide behaviour: the census takes a cited constant as
// the owner's decision, and an uncited one as a number without provenance.
const decidedProbe = `package probe

import "overgo/internal/decided"

func Admit(gain float64, size int) bool {
	if gain > decided.FixtureGain {
		return false
	}
	return gain < decided.Uncited // want threshold
}
`

// TestADecidedNumberIsTheAnswerItsCommitHolds holds each constant of the decided package to the owner's answer that a
// landing recorded, as the plan's lifecycle leaves it: a decision asked in the plan is answered there, and the next
// landing records its question and answer in its message while its plan holds the decision no more. A landing of the
// checkout's own history, 86be5a6fb, is read so, its question from the plan it landed on and its answer from its
// message. A fixture repository lands answers the same way, and its decided
// package's constants citing that landing are held: the false-gain level stated as 0.05 and the request bound as
// 24 MiB pass, and a value the answer does not state, a constant citing another's decision, one citing nothing and one
// citing a commit that recorded no answer are refused; the census takes the cited constant as the owner's decision and
// counts the uncited one. The checkout's decided constants each hold.
func TestADecidedNumberIsTheAnswerItsCommitHolds(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	repo := t.TempDir()
	git := fixtureGit(t, repo)
	git("init", "-q")
	type askedDecision struct {
		ID       string `json:"id"`
		Question string `json:"question"`
	}
	writePlan := func(decisions ...askedDecision) {
		t.Helper()
		testcheck.WriteTextFile(t, repo, "docs/plan.json", string(testcheck.Must(json.Marshal(map[string]any{"decisions": decisions}))(t)))
	}
	writePlan()
	git("add", "-A")
	git("commit", "-q", "-m", "plan: begin")
	asked := []askedDecision{
		{ID: "fixture-gain", Question: "At what false-gain level is a gain admitted?"},
		{ID: "request-bytes", Question: "How large may a request's media be?"},
		{ID: "mismatched", Question: "Which level does the mismatched constant hold?"},
		{ID: "unanswered", Question: "How many does the unanswered constant count?"},
	}
	writePlan(asked...)
	git("add", "-A")
	git("commit", "-q", "-m", "plan: ask the fixture's decisions")
	askedAt := git("rev-parse", "HEAD")
	// The landing records each answer beside its question and leaves the open decision alone in its plan.
	message := "plan: land the fixture's answers\n\nPlan, since the last landing:\n"
	for index, answer := range []string{"0.05", "24 MiB", "0.02"} {
		message += decided.AnsweredLine(asked[index].ID, asked[index].Question) + answer + "\n"
	}
	writePlan(asked[3])
	git("add", "-A")
	git("commit", "-q", "-m", message)
	landedAt := git("rev-parse", "HEAD")

	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, decidedDir+"/decided.go", decidedFixture(landedAt, askedAt))
	testcheck.WriteTextFile(t, repo, "internal/probe/probe.go", decidedProbe)
	snapshot := testcheck.Must(gosyntax.DiscoverGo(repo, "internal"))(t)
	numbers := testcheck.Must(decidedNumbers(snapshot))(t)
	refused := testcheck.Must(decidedRefusals(ctx, repo, numbers))(t)
	var named []string
	for _, refusal := range refused {
		_, rest, _ := strings.Cut(refusal, "decided constant ")
		name, _, _ := strings.Cut(rest, " ")
		named = append(named, name)
	}
	if want := []string{"Mismatched", "OtherGain", "Uncited", "Unanswered"}; !slices.Equal(named, want) {
		t.Errorf("the fixture's refused decided constants are %q, want %q:\n%s", named, want, strings.Join(refused, "\n"))
	}
	var found []string
	for _, number := range testcheck.Must(decidingNumbers(snapshot, "overgo"))(t) {
		found = append(found, fmt.Sprintf("%s:%d %s", number.file, number.line, number.class))
	}
	if want := []string{"internal/probe/probe.go:9 threshold"}; !slices.Equal(found, want) {
		t.Errorf("the census of the fixture finds %q, want only the place reading the uncited constant: %q", found, want)
	}
	if unbound := testcheck.Must(unboundDefinitions(snapshot, "overgo"))(t); !slices.Equal(unbound, []string{decidedDir + ".Uncited"}) {
		t.Errorf("the fixture's unbound definitions are %q, want only the uncited decided constant", unbound)
	}

	question, answer, err := decided.RecordedAnswer(ctx, checkoutRoot, "86be5a6fb", "gemma-throughput-qualification")
	testcheck.NoError(t, err)
	if !strings.HasPrefix(question, "linux-close/gemma needs measured Gemma throughput") || !strings.HasPrefix(answer, "Adopt measured-rounds/2 for paired wall throughput.") {
		t.Errorf("86be5a6fb's recorded decision reads as question %q and answer %q", question, answer)
	}

	live := testcheck.Must(decidedNumbers(testcheck.Must(liveTree())(t)))(t)
	for _, refusal := range testcheck.Must(decidedRefusals(ctx, checkoutRoot, live))(t) {
		t.Error(refusal)
	}
}
