package webuilane

import (
	"encoding/json"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestReviewMeasures pins each criterion on a synthetic source: a swallow
// with a reviewed comment is not counted, a control inside a label or
// with a placeholder is named, a button with text is named, and the rest
// count once each.
func TestReviewMeasures(t *testing.T) {
	t.Parallel()
	source := `const a = fetch("/x").catch(() => null);
const b = fetch("/y").catch(() => null) /* reviewed: the count route refuses for a relay */;
const c = load().catch(() => {});
if (!window.confirm("sure?")) return;
const title = prompt("title");
const one = el("input", { class: "text" });
const two = el("label", { class: "control" }, "Epochs", el("input", { type: "number" }));
const three = el("select", { class: "text" });
const four = el("input", { placeholder: "search" });
const five = el("input", { type: "file" });
const six = el("button", { class: "btn" });
const seven = el("button", { class: "btn", text: "go" });
const eight = el("button", { class: "btn" }, "go");
const nine = el("button", { class: "btn", text, onclick: () => go(item) });
const ten = el("button", { class: "btn", onclick: () => {
  go();
} }, "go");
const eleven = el("input", {
  class: "text", placeholder: "spans lines",
});
const twelve = el("button", { class: "btn" }, options.sendLabel || "send");
const styled = el("div", { style: "width:80px" });
const nested = a ? b ? 1 : 2 : 3;
setTimeout(tick, 1000); setInterval(poll, interval);
// TODO: later
`
	review := ReviewMeasures(source)
	// four and eleven carry only a placeholder, which names nothing.
	want := Review{SilentFallbacks: 2, WindowDialogs: 2, UnnamedControls: 4, UnnamedButtons: 1, InlineStyles: 1, TimerLiterals: 1, DebtMarkers: 1}
	if review != want {
		t.Fatalf("review = %+v, want %+v", review, want)
	}
	var combined Review
	combined.Add(review)
	combined.Add(review)
	if combined != ReviewMeasures(source+source) {
		t.Fatal("shared aggregation differs from measuring both sources")
	}
	if (ReviewMeasures("const x = el(\"input\", { \"aria-label\": \"name\" });") != Review{}) {
		t.Fatal("a named input counted")
	}
}

// webuiReviewCeiling: the review criteria ReviewMeasures counts, each at its
// measured value when the census landed (webui-quality-census); they only tighten.
var webuiReviewCeiling = Review{
	SilentFallbacks: 0, WindowDialogs: 0, UnnamedControls: 0, UnnamedButtons: 0,
	InlineStyles: 0, TimerLiterals: 0, DebtMarkers: 0,
}

// clientJavaScript returns every JavaScript source of the served client by its path under the client's directory.
//   - the client's directory = the directory of StylesheetPath, which internal/server embeds whole
//   - a directory that holds no JavaScript is refused, because a ratchet over nothing holds nothing
func clientJavaScript(t *testing.T) map[string]string {
	t.Helper()
	client := os.DirFS(filepath.Join("..", "..", filepath.FromSlash(path.Dir(StylesheetPath))))
	sources := map[string]string{}
	testcheck.NoError(t, fs.WalkDir(client, ".", func(name string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !entry.IsDir() && strings.HasSuffix(name, ".js") {
			data, err := fs.ReadFile(client, name)
			if err != nil {
				return err
			}
			sources[name] = string(data)
		}
		return nil
	}))
	if len(sources) == 0 {
		t.Fatalf("%s holds no JavaScript source", path.Dir(StylesheetPath))
	}
	return sources
}

// TestTheReviewRatchetCountsNoNestedTernary holds ternary-veto/do (SQA-488): the review ratchet counts no nested
// ternary. A fixture holding one on one line reviews to no such count, and the ratchet's report names none. The count
// read a nested ternary only within one physical line, so a line break after the outer question mark passed the same
// expression; it refused moss-sharpened-pair/do, moss-sharpened-pair/page and moss-page/pictures, whose other counts
// were zero, each cured by reflowing or naming the inner choice. A count a line break defeats is no rule, and
// readability stays with review.
func TestTheReviewRatchetCountsNoNestedTernary(t *testing.T) {
	t.Parallel()
	reported := testcheck.Must(json.Marshal(ReviewMeasures("const nested = a ? b ? 1 : 2 : 3;\n")))(t)
	if strings.Contains(string(reported), "ternar") {
		t.Errorf("the review of a nested ternary reports %s; want no count of it", reported)
	}
}

// TestWebUIReviewRatchet holds the client to the review criteria at their
// measured values: a source that adds a silent fallback, a dialog, an
// unnamed control, inline styling, a timer literal or a
// debt marker fails here, and each ceiling only tightens as rows pay it.
func TestWebUIReviewRatchet(t *testing.T) {
	t.Parallel()
	var review Review
	largest := 0
	for name, source := range clientJavaScript(t) {
		measured := ReviewMeasures(source)
		if measured.SilentFallbacks+measured.WindowDialogs+measured.UnnamedControls+measured.UnnamedButtons > 0 {
			t.Logf("%s: %+v", name, measured)
		}
		review.Add(measured)
		largest = max(largest, strings.Count(source, "\n"))
	}
	for _, check := range []struct {
		name           string
		value, ceiling int
	}{
		{"silent fallbacks", review.SilentFallbacks, webuiReviewCeiling.SilentFallbacks},
		{"window dialogs", review.WindowDialogs, webuiReviewCeiling.WindowDialogs},
		{"unnamed controls", review.UnnamedControls, webuiReviewCeiling.UnnamedControls},
		{"unnamed buttons", review.UnnamedButtons, webuiReviewCeiling.UnnamedButtons},
		{"inline styles", review.InlineStyles, webuiReviewCeiling.InlineStyles},
		{"timer literals", review.TimerLiterals, webuiReviewCeiling.TimerLiterals},
		{"debt markers", review.DebtMarkers, webuiReviewCeiling.DebtMarkers},
	} {
		if check.value > check.ceiling {
			t.Errorf("%s = %d, ceiling %d", check.name, check.value, check.ceiling)
		}
	}
	t.Logf("review ratchet: %+v largest=%d", review, largest)
}

// TestAnIgnoredFailureSaysWhy holds the page to swallowing a failure in one place, its helper quiet, which takes the
// reason as an argument (quiet-failure/do). The review counts a catch that swallows a failure unless a comment that
// begins reviewed stands straight after its closing parenthesis; on 2026-11-28 a catch whose reason stood after the
// semicolon was counted and its change refused. The page's scripts now hold one such comment, the helper's own, so
// there is no place left to put one wrongly; and each call of the helper gives its reason as words written there.
func TestAnIgnoredFailureSaysWhy(t *testing.T) {
	t.Parallel()
	reviewed, calls := 0, 0
	for name, source := range clientJavaScript(t) {
		for line := range strings.SplitSeq(source, "\n") {
			if strings.Contains(line, "/* reviewed:") {
				if reviewed++; name != "boot.js" || !strings.Contains(line, "return promise.catch(() => null)") {
					t.Errorf("%s swallows a failure outside the helper: %s", name, strings.TrimSpace(line))
				}
			}
		}
		for _, call := range strings.Split(source, "overgo.quiet(")[1:] {
			calls++
			// The reason is the call's last argument, a string written at the call, before the parenthesis that closes it.
			end := strings.Index(call, "\");")
			if end < 0 || strings.LastIndex(call[:end], "\"") <= 0 || strings.TrimSpace(call[strings.LastIndex(call[:end], "\"")+1:end]) == "" {
				t.Errorf("%s calls the helper with no reason written at the call: overgo.quiet(%.80s", name, call)
			}
		}
	}
	if reviewed != 1 || calls < 2 {
		t.Fatalf("the page's scripts hold %d reviewed catches and %d calls of the helper, want the helper's one catch and the calls that go through it", reviewed, calls)
	}
}
