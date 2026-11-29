package webuilane

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestReadmeSaysWhatOpeningThePageCosts holds the README's sentence on the page's open to the record that keeps it
// (page-close/do). The sentence is written from the record's first line and its last, so a measurement appended to
// the record leaves the README behind until the sentence is written again, and this says which sentence to write. A
// record of one measurement, of none, or of a line that is no measurement, gives no sentence.
func TestReadmeSaysWhatOpeningThePageCosts(t *testing.T) {
	t.Parallel()
	began := `{"commit":"aaaa","first":{"requests":40,"transferred":620686},"second":{"requests":40,"transferred":620806}}`
	between := `{"commit":"bbbb","first":{"requests":41,"transferred":300000},"second":{"requests":41,"transferred":300000}}`
	last := `{"commit":"cccc","first":{"requests":42,"transferred":200406},"second":{"requests":41,"transferred":25592}}`
	sentence := testcheck.Must(PageOpenSentence([]byte(began + "\n" + between + "\n" + last + "\n")))(t)
	want := "Opening the workbench moves 200 kB in 42 requests and opening it again 26 kB in 41; when the measuring began an open moved 621 kB and a second open 621 kB (the first and last lines of [the page-open record](docs/verification/webui-load.jsonl))."
	if sentence != want {
		t.Fatalf("the sentence is\n%s\nwant\n%s", sentence, want)
	}
	for name, record := range map[string]string{"one measurement": began, "none": "", "a line that is no measurement": began + "\nnot a line", "a measurement of nothing": began + "\n{}"} {
		if sentence, err := PageOpenSentence([]byte(record)); err == nil {
			t.Errorf("a record of %s gave the sentence %q", name, sentence)
		}
	}
	// The README's own sentence is the record's, whatever lines the README breaks it over.
	root := filepath.Join("..", "..")
	record := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(PageOpenRecord))))(t)
	held := testcheck.Must(PageOpenSentence(record))(t)
	readme := strings.Join(strings.Fields(string(testcheck.Must(os.ReadFile(filepath.Join(root, "README.md")))(t))), " ")
	if !strings.Contains(readme, held) {
		t.Fatalf("the README does not say what opening the page costs as the record's first and last lines have it; write:\n%s", held)
	}
}
