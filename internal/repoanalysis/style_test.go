package repoanalysis

import (
	"fmt"
	"go/ast"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

func TestRepositoryGoStyleComplete(t *testing.T) {
	t.Parallel()
	report := repositoryGoStyleReport(t)
	justified := map[goStyleKind]string{
		goStyleFormat:     "untouched CRLF files normalize when edited",
		goStylePackageDoc: "package documentation follows ownership migration",
		goStyleExportDoc:  "export documentation follows consumer-led surface reduction",
		goStyleErrorText:  "capitalized model and protocol names remain proper nouns",
	}
	var findings []string
	for _, finding := range report.Findings {
		if justified[finding.Kind] == "" {
			findings = append(findings, fmt.Sprintf("%s:%d:%s:%s", finding.File, finding.Line, finding.Kind, finding.Symbol))
		}
	}
	if len(findings) != 0 {
		t.Fatalf("%d unclassified style findings:\n%s", len(findings), strings.Join(findings, "\n"))
	}
}

func repositoryGoStyleReport(t *testing.T) goStyleReport {
	return liveRepositoryCensus(t, goStyleCensus)
}

func liveRepositoryCensus[T any](t *testing.T, census func(gosyntax.Snapshot) (T, error)) T {
	t.Helper()
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	snapshot := testcheck.Must(gosyntax.DiscoverGo(root, "cmd", "internal"))(t)
	report := testcheck.Must(census(snapshot))(t)
	return report
}

func TestGoStyleCensus(t *testing.T) {
	t.Parallel()
	snapshot := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{
		"good/good.go": []byte("// Package good provides fixtures.\npackage good\n\n// Item represents a value.\ntype Item struct{}\n\n// Value returns the item value.\nfunc (i Item) Value() int { return 1 }\n"),
		"bad/bad.go": []byte(`package bad
import "fmt"
type Public struct{}
func (receiver Public) GetUrl()(result int) {
	if true {
		return
	}
	_ = fmt.Errorf("Bad value")
	_ = receiver
	_ = receiver
	_ = receiver
	_ = receiver
	_ = receiver
	return
}
`),
	}))(t)
	report := testcheck.Must(goStyleCensus(snapshot))(t)
	for _, kind := range []goStyleKind{
		goStyleFormat, goStylePackageDoc, goStyleExportDoc, goStyleInitialism,
		goStyleGetter, goStyleNamedResult, goStyleNakedReturn, goStyleErrorText,
	} {
		if !hasStyleFinding(report, kind) {
			t.Fatalf("%s finding is absent: %+v", kind, report.Findings)
		}
	}
}

// TestGoStyleDeltaKeysPackageDocByPackage passes a file added to a package
// that already lacked its comment, though the new file sorts first and the
// finding is shown at it, and still refuses a change that removes a
// package's comment.
func TestGoStyleDeltaKeysPackageDocByPackage(t *testing.T) {
	t.Parallel()
	snapshot := func(files map[string]string) gosyntax.Snapshot {
		t.Helper()
		overlay := map[string][]byte{}
		for name, source := range files {
			overlay[name] = []byte(source)
		}
		result := testcheck.Must((gosyntax.Snapshot{}).Overlay(overlay))(t)
		return result
	}
	undocumented := snapshot(map[string]string{"p/b.go": "package p\n"})
	added := snapshot(map[string]string{"p/b.go": "package p\n", "p/a_test.go": "package p\n"})
	if err := ValidateGoStyleDelta(added, undocumented); err != nil {
		t.Fatalf("a file added to an undocumented package was refused: %v", err)
	}
	documented := snapshot(map[string]string{"p/b.go": "// Package p is a fixture.\npackage p\n"})
	if err := ValidateGoStyleDelta(undocumented, documented); err == nil || !strings.Contains(err.Error(), string(goStylePackageDoc)) {
		t.Fatalf("removing a package comment was not refused: %v", err)
	}
}

// TestAnExportDocFindingNamesWhatItLacks holds an exported declaration's finding to an edit that supplies what a
// name-led comment needs, the name that opens it; a comment that opens with the name and ends with no period is no
// finding (style-vetoes/doc-period).
func TestAnExportDocFindingNamesWhatItLacks(t *testing.T) {
	t.Parallel()
	prior := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"p/a.go": []byte("// Package p is a fixture.\npackage p\n")}))(t)
	current := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"p/a.go": []byte(
		"// Package p is a fixture.\npackage p\n\n// Named opens with its name and lacks its period\nfunc Named() {}\n\n// It opens with another word.\nfunc Unnamed() {}\n")}))(t)
	err := ValidateGoStyleDelta(current, prior)
	const want = "export-doc:Unnamed (exported function needs a name-led sentence; edit: write a comment that opens with `// Unnamed `, above line 8)"
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("the findings %v do not say %q", err, want)
	}
	if strings.Contains(err.Error(), "export-doc:Named") {
		t.Errorf("a comment opening with its name and lacking only a period was a finding: %v", err)
	}
}

func TestGoStyleApplicability(t *testing.T) {
	t.Parallel()
	snapshot := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{
		"p/a.go":      []byte("// Package p owns values.\npackage p\ntype local struct{}\nfunc (long local) one() {}\nfunc (long local) Identity() {}\nfunc (long local) GetRows(rows []int) []int { return rows }\n"),
		"p/b.go":      []byte("package p\nfunc (other local) two() {}\n"),
		"p/a_test.go": []byte("package p\nfunc ExportedFixture() {}\n"),
	}))(t)
	report := testcheck.Must(goStyleCensus(snapshot))(t)
	if !hasStyleFinding(report, goStyleReceiverConsistency) {
		t.Fatalf("receiver inconsistency is absent: %+v", report.Findings)
	}
	for _, finding := range report.Findings {
		if finding.Kind == goStyleExportDoc && finding.Symbol == "ExportedFixture" {
			t.Fatalf("test helper required production Godoc: %+v", finding)
		}
		if finding.Kind == goStyleInitialism && finding.Symbol == "Identity" {
			t.Fatalf("word was treated as an initialism: %+v", finding)
		}
		if finding.Kind == goStyleGetter && finding.Symbol == "GetRows" {
			t.Fatalf("operation was treated as an accessor: %+v", finding)
		}
	}
}

func TestGoStyleGeneratedExclusion(t *testing.T) {
	t.Parallel()
	snapshot := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{
		"generated/value.go": []byte("// Code generated by fixture. DO NOT EDIT.\npackage generated\ntype Public struct{}\n"),
	}))(t)
	report := testcheck.Must(goStyleCensus(snapshot))(t)
	if report.Excluded != 1 || len(report.Findings) != 0 {
		t.Fatalf("generated census = %+v", report)
	}
}

func hasStyleFinding(report goStyleReport, kind goStyleKind) bool {
	for _, finding := range report.Findings {
		if finding.Kind == kind {
			return true
		}
	}
	return false
}

// TestAnExportedCommentMayEndWithItsExample holds style-vetoes/doc-period (SQA-499): an exported name's comment is held
// to begin with its name, not to end with a period. A method whose comment's first sentence ends with a period and
// whose last line is an indented example call is valid; a comment that does not begin with its name stays refused.
// The whole comment had been held to end with a period, so the documented example was refused while the same method
// with its first sentence alone passed; eight rules refusals named export-doc, served-answers/absent's among them.
func TestAnExportedCommentMayEndWithItsExample(t *testing.T) {
	t.Parallel()
	comment := func(lines ...string) *ast.CommentGroup {
		group := &ast.CommentGroup{}
		for _, line := range lines {
			group.List = append(group.List, &ast.Comment{Text: "//" + line})
		}
		return group
	}
	example := comment(" Unwrap returns fs.ErrNotExist.", "", "\terrors.Is(err, fs.ErrNotExist)")
	if !validDoc(example, "Unwrap") {
		t.Error("a comment beginning with its name and closing with an indented example was refused")
	}
	if validDoc(comment(" Returns fs.ErrNotExist."), "Unwrap") {
		t.Error("a comment that does not begin with its name was taken")
	}
}

// TestABlocksCommentThatNamesEachConstantDescribesIt holds the exported-comment rule to its purpose over a block of
// declarations (comment-rule/do): a name with no comment of its own is described where a sentence of the block's
// comment opens with it, and is a finding where none does. On 2026-11-28 two constants under one comment that said
// what each is were refused, for the second had no comment that opens with its own name. A declaration that stands
// alone is held to a comment that opens with its name, as before.
func TestABlocksCommentThatNamesEachConstantDescribesIt(t *testing.T) {
	t.Parallel()
	prior := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"p/a.go": []byte("// Package p is a fixture.\npackage p\n")}))(t)
	current := testcheck.Must((gosyntax.Snapshot{}).Overlay(map[string][]byte{"p/a.go": []byte(
		"// Package p is a fixture.\npackage p\n\n// First is the lesser. Second is the greater,\n// twice the first.\nconst (\n\tFirst  = 1\n\tSecond = 2\n\tThird  = 3\n)\n\n// It is alone. Alone is not what opens it.\nconst Alone = 4\n")}))(t)
	err := ValidateGoStyleDelta(current, prior)
	if err == nil || !strings.Contains(err.Error(), "export-doc:Third ") || !strings.Contains(err.Error(), "export-doc:Alone ") {
		t.Fatalf("the findings %v do not name the constant its block's comment leaves out, and the one that stands alone under a comment that opens with another word", err)
	}
	if strings.Contains(err.Error(), "export-doc:First") || strings.Contains(err.Error(), "export-doc:Second") {
		t.Fatalf("a constant its block's comment describes was a finding: %v", err)
	}
}
