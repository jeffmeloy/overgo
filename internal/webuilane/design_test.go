package webuilane

import (
	"bytes"
	"encoding/json"
	"flag"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// update has the design test write the document it derives, as golden files are rewritten:
// go test ./internal/webuilane -run '^TestDesignDocumentMatchesStylesheet$' -args -update.
var update = flag.Bool("update", false, "write the design document the stylesheet derives")

// readableContrast is the level-AA ratio body text must reach on its
// background, the threshold the layout audit measures pages against.
const readableContrast = 4.5

func derivedDesign(t *testing.T) (DesignDocument, []byte) {
	t.Helper()
	root := filepath.Join("..", "..")
	stylesheet := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(StylesheetPath))))(t)
	document := testcheck.Must(ParseDesign(string(stylesheet)))(t)
	encoded := testcheck.Must(EncodeDesign(document))(t)
	return document, encoded
}

// TestDesignDocumentMatchesStylesheet holds the published design document to
// the stylesheet it is derived from: style.css is the only token source, so
// a token changed there without the document derived again (-update) leaves it
// stale and this test names the drift.
func TestDesignDocumentMatchesStylesheet(t *testing.T) {
	t.Parallel()
	document, derived := derivedDesign(t)
	path := filepath.Join("..", "..", filepath.FromSlash(DesignDocumentPath))
	if *update {
		testcheck.NoError(t, os.WriteFile(path, derived, 0o644))
	}
	published, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%s: %v (derive it with -args -update)", DesignDocumentPath, err)
	}
	if !bytes.Equal(published, derived) {
		t.Fatalf("%s differs from %s; derive it again: go test ./internal/webuilane -run '^TestDesignDocumentMatchesStylesheet$' -args -update", DesignDocumentPath, StylesheetPath)
	}
	if len(document.Schemes) != 2 || len(document.Spacing) == 0 || len(document.Type) == 0 || len(document.Radius) == 0 {
		t.Fatalf("design document = %+v", document)
	}
	var decoded DesignDocument
	if err := json.Unmarshal(published, &decoded); err != nil || decoded.Source != StylesheetPath {
		t.Fatalf("published document decodes as %+v, %v", decoded.Source, err)
	}
}

// TestDesignMeasuresThePairsTheStylesheetPaints derives the pairs to measure
// from the stylesheet's own rules: the check once measured on-accent on the
// accent while buttons painted bg0 on it, and never measured ink on the
// translucent highlight of the active tab, so pairs read on screen went
// unmeasured. A translucent background counts at the worst surface under it.
func TestDesignMeasuresThePairsTheStylesheetPaints(t *testing.T) {
	t.Parallel()
	document, _ := derivedDesign(t)
	for _, scheme := range document.Schemes {
		measured := map[string]bool{}
		for _, pair := range scheme.Contrast {
			measured[pair.Foreground+" on "+pair.Background] = true
		}
		for _, painted := range []string{"on-accent on acc", "ink on acc-soft"} {
			if !measured[painted] {
				t.Errorf("%s: the stylesheet paints %s and the design does not measure it", scheme.Name, painted)
			}
		}
	}
	rule := ".x { color:var(--ink); /* note; */ background:var(--acc-soft); } .y { color:red; background:var(--bg0); }"
	if pairs := paintedPairs(cssRule{rules: parseCSS(rule)}); len(pairs) != 1 || pairs[0] != [2]string{"ink", "acc-soft"} {
		t.Fatalf("painted pairs of %q = %v", rule, pairs)
	}
	soft, ok, err := parseColour("rgba(255,255,255,.5)")
	if !ok || err != nil {
		t.Fatalf("half white does not read: %t %v", ok, err)
	}
	if seen := soft.over(colour{alpha: 1}); seen.channels[0] != 127.5 || seen.alpha != 1 {
		t.Fatalf("half white over black = %+v", seen)
	}
}

// TestCraftFloorTokenContrast measures every text token on every surface,
// and the accent's own text on the accent, in both colour schemes: each pair
// reads at the level-AA ratio. Dark error red on the raised surfaces and
// light success green on the highest one once fell short.
func TestCraftFloorTokenContrast(t *testing.T) {
	t.Parallel()
	document, _ := derivedDesign(t)
	pairs := 0
	for _, scheme := range document.Schemes {
		for _, pair := range scheme.Contrast {
			pairs++
			if pair.Ratio < readableContrast {
				t.Errorf("%s: %s on %s reads at %.2f:1, below %.1f:1", scheme.Name, pair.Foreground, pair.Background, pair.Ratio, readableContrast)
			}
		}
	}
	if least := 2 * len(textTokens) * len(surfaceTokens); pairs <= least {
		t.Fatalf("measured %d pairs, want every text token on every surface (%d) and the painted pairs beside", pairs, least)
	}
	white, okWhite, whiteErr := parseColour("#fff")
	black, okBlack, blackErr := parseColour("#000000")
	if !okWhite || !okBlack || whiteErr != nil || blackErr != nil {
		t.Fatalf("short and long hex colours must parse: %v %v", whiteErr, blackErr)
	}
	// A value that is no colour names none; one written as a colour that does not read is an error.
	if _, ok, err := parseColour("0 1px 2px rgba(0,0,0,.2)"); ok || err != nil {
		t.Fatalf("a shadow reads as a colour %t (%v)", ok, err)
	}
	for _, unread := range []string{"rgb(1,2,x)", "rgba(1,2)", "#ggg", "#12345"} {
		if _, ok, err := parseColour(unread); ok || err == nil {
			t.Errorf("%q reads as colour %t with no error; want an error", unread, ok)
		}
	}
	if ratio := contrast(white, black); ratio != 21 {
		t.Fatalf("white on black = %v, want 21", ratio)
	}
}

// hairlinePixels is the widest literal length a spacing, radius or type size
// may hold outside the scales: a hairline offset, never a step.
const hairlinePixels = 2

// scaledProperty names the properties whose lengths read the spacing, radius
// and type scales.
func scaledProperty(property string) bool {
	return strings.HasPrefix(property, "margin") || strings.HasPrefix(property, "padding") ||
		slices.Contains([]string{"gap", "row-gap", "column-gap", "border-radius", "font", "font-size"}, property)
}

func stylesheetRules(t *testing.T) []cssRule {
	t.Helper()
	stylesheet := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(StylesheetPath))))(t)
	return parseCSS(string(stylesheet))
}

// TestStylesheetReadsItsScales holds every spacing, radius and type size to
// the stylesheet's own scales: a literal past a hairline is a step the scale
// lacks or a drift from it, which is how 5, 6, 10, 14, 18 and 22px gaps came
// to sit beside the 4-8-12-16-24 scale and no two panels spaced alike.
func TestStylesheetReadsItsScales(t *testing.T) {
	t.Parallel()
	cssRule{rules: stylesheetRules(t)}.walk(func(rule cssRule) {
		for _, declaration := range rule.declarations {
			if !scaledProperty(declaration.property) {
				continue
			}
			for _, word := range strings.FieldsFunc(declaration.value, func(r rune) bool { return strings.ContainsRune(" (),/", r) }) {
				number, isPixels := strings.CutSuffix(word, "px")
				if length, err := strconv.ParseFloat(number, 64); isPixels && err == nil && math.Abs(length) > hairlinePixels {
					t.Errorf("%s { %s:%s } reads no scale; use a --s, --t or --radius token", rule.prelude, declaration.property, declaration.value)
				}
			}
		}
	})
}

// TestStylesheetSetsEachPropertyOnce holds each selector to one value per
// property within a block: a later rule that sets it again leaves the first
// declaration dead, so the source no longer says what shows -- the flat
// surfaces once kept a border, radius and fill that a rule further down
// cancelled.
func TestStylesheetSetsEachPropertyOnce(t *testing.T) {
	t.Parallel()
	var visit func(block string, rules []cssRule)
	visit = func(block string, rules []cssRule) {
		declared := map[string]string{}
		for _, rule := range rules {
			if strings.HasPrefix(rule.prelude, "@") {
				visit(rule.prelude, rule.rules)
				continue
			}
			for selector := range strings.SplitSeq(rule.prelude, ",") {
				for _, declaration := range rule.declarations {
					key := strings.TrimSpace(selector) + " { " + declaration.property
					if first, found := declared[key]; found {
						t.Errorf("%s: %s } is set again by %q after %q", block, key, rule.prelude, first)
					}
					declared[key] = rule.prelude
				}
			}
		}
	}
	visit("top level", stylesheetRules(t))
}
