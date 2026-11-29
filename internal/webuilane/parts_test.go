package webuilane

import (
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// partNames are the parts every tab is built from, each a function the parts file declares.
var partNames = []string{"el", "clear", "errorBanner", "friendlyError", "failure", "runner", "stat", "fold", "headerRow", "tableRow", "table", "field", "section", "sectionsInto", "heading", "absent", "empty", "refused", "action", "icon", "latest"}

// declares counts the function declarations of name in JavaScript source, read from its tokens.
func declares(source, name string) int {
	var code []jsToken
	for _, token := range tokenizeJS(source) {
		if token.kind != jsComment {
			code = append(code, token)
		}
	}
	count := 0
	for index, token := range code {
		if token.is(jsIdentifier, "function") && index+2 < len(code) && code[index+1].is(jsIdentifier, name) && code[index+2].is(jsPunctuator, "(") {
			count++
		}
	}
	return count
}

// TestThePartsLiveInOneFile holds the parts every tab is built from to one file (page-parts/parts): the parts file
// declares each once, the shell's script declares none of them, and the page lists the parts file ahead of the shell,
// which reads the parts as it starts. They had stood in the shell's script, 1,470 lines that held the client, the
// loader, the shell and the parts together, so a rule for how a part looks had no one place to be set.
func TestThePartsLiveInOneFile(t *testing.T) {
	t.Parallel()
	sources := clientJavaScript(t)
	parts, shell := sources[partsFile], sources["boot.js"]
	if parts == "" || shell == "" {
		t.Fatalf("the client holds %s (%d bytes) and boot.js (%d bytes); want both", partsFile, len(parts), len(shell))
	}
	for _, name := range partNames {
		if declared := declares(parts, name); declared != 1 {
			t.Errorf("%s declares %s %d times; want once", partsFile, name, declared)
		}
		if declared := declares(shell, name); declared != 0 {
			t.Errorf("boot.js declares %s %d times; want it read from %s", name, declared, partsFile)
		}
	}
	page := string(testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path.Dir(StylesheetPath)), "index.html")))(t))
	first, second := strings.Index(page, `src="/`+partsFile+`"`), strings.Index(page, `src="/boot.js"`)
	if first < 0 || second < 0 || first > second {
		t.Errorf("the page lists %s at %d and boot.js at %d; want the parts file first, since the shell reads the parts as it starts", partsFile, first, second)
	}
}
