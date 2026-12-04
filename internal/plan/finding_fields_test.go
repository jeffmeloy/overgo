package plan

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAFindingHoldsItsFiveFields holds the review's register to one ranking with no severity labels (SQA-630): a
// finding holds its id, the files it cites, the input that shows it, what is expected of that input and what actually
// happens, ordered by severity in the register itself. The reader's type holds those five alone, a finding naming its
// severity or status is refused, and each finding the register holds gives all five.
func TestAFindingHoldsItsFiveFields(t *testing.T) {
	t.Parallel()
	read := reflect.TypeFor[openFinding]()
	fields := make([]string, read.NumField())
	for index := range fields {
		fields[index], _, _ = strings.Cut(read.Field(index).Tag.Get("json"), ",")
	}
	if want := []string{"id", "files", "input", "expected", "actual"}; !slices.Equal(fields, want) {
		t.Fatalf("a finding is read as %v, want %v", fields, want)
	}
	for name, bad := range map[string]string{
		"status":   `{"findings": [{"id": "SQA-1", "files": ["p/p.go"], "input": "i", "expected": "e", "actual": "a", "status": "open"}]}`,
		"severity": `{"findings": [{"id": "SQA-1", "severity": "P2", "files": ["p/p.go"], "input": "i", "expected": "e", "actual": "a"}]}`,
	} {
		if _, err := readFindings([]byte(bad)); err == nil {
			t.Fatalf("a finding naming its %s was read", name)
		}
	}
	register := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(FindingsRegister))))(t)
	for _, finding := range testcheck.Must(readFindings(register))(t) {
		value := reflect.ValueOf(finding)
		for index, field := range fields {
			if value.Field(index).IsZero() {
				t.Errorf("%s %s gives no %s", FindingsRegister, finding.ID, field)
			}
		}
	}
}
