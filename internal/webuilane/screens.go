package webuilane

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/clioptions"
)

// escapeVirtualKey is the Windows VK_ESCAPE value required by Chromium's
// Input.dispatchKeyEvent to perform the browser's native dialog dismissal.
const escapeVirtualKey = 27

// Screenshot captures the viewport as PNG bytes through the browser's own
// screenshot command: what a reader sees, never a guess at it.
func (browser *Browser) Screenshot(ctx context.Context) ([]byte, error) {
	var response struct {
		Data string `json:"data"`
	}
	if err := browser.Call(ctx, "Page.captureScreenshot", map[string]any{"format": "png"}, &response); err != nil {
		return nil, err
	}
	if response.Data == "" {
		return nil, errors.New("webui lane: the browser returned no screenshot")
	}
	return base64.StdEncoding.DecodeString(response.Data)
}

// LayoutFinding is one measured layout fault on the page: what kind, the
// element it sits on, and the measurement behind it.
type LayoutFinding struct {
	Kind     string `json:"kind"`
	Selector string `json:"selector"`
	Detail   string `json:"detail"`
}

// Layout fault kinds the audit measures; the script names them from here.
const (
	// layoutOverflow: the document is wider than the viewport.
	layoutOverflow = "horizontal-overflow"
	// layoutOutside: a control or card lies outside the viewport's width.
	layoutOutside = "outside-viewport"
	// layoutOverlap: two fixed or sticky surfaces overlap.
	layoutOverlap = "overlapping-surfaces"
	// layoutClipped: single-line text is cut without an ellipsis.
	layoutClipped = "clipped-text"
	// layoutSmall: a control is narrower or shorter than a finger's target.
	layoutSmall = "small-control"
	// layoutContrast: text sits on its background below the readable ratio.
	layoutContrast = "low-contrast"
	// layoutHeader: on a phone the header takes too much of the first screen before the content.
	layoutHeader = "header-share"
	// layoutUnlabelled: a control with no accessible name (a placeholder is not one).
	layoutUnlabelled = "unlabelled-control"
	// layoutIgnoredLabel: an aria-label on an element without a role, which assistive technology ignores.
	layoutIgnoredLabel = "ignored-label"
	// mountError: a tab mounted with an error banner in its panel or a page error.
	mountError = "mount-error"
	// The design floor (impeccable's detector rules the workbench holds itself to):
	// layoutGlyph: a control or disclosure whose only mark is a text glyph standing in for a drawn icon.
	layoutGlyph = "glyph-icon"
	// layoutSqueezedIcon: a control's drawn icon squeezed too small to make out, as a box's padding squeezes one it
	// leaves no room (page-close/real-use: the microphone's icon stood four pixels wide in a button that passed every
	// other measure).
	layoutSqueezedIcon = "squeezed-icon"
	// layoutFlatHeading: a heading less than a clear step above the body text, so the hierarchy reads flat.
	layoutFlatHeading = "flat-heading"
	// layoutGradient: a gradient painted as a fill, where a surface or bar takes one colour.
	layoutGradient = "gradient-fill"
	// layoutFaded: live text dimmed by opacity, which escapes the contrast check its colour would face.
	layoutFaded = "faded-text"
	// The outline (page-layout/outline):
	// layoutNoTitle: an open tab without exactly one title, the heading a level above its sections.
	layoutNoTitle = "no-title"
	// layoutHeadingSkip: a heading more than one level below the heading before it, so a reader moving by headings
	// meets a gap.
	layoutHeadingSkip = "heading-skip"
	// layoutFalseHeading: an element drawn as a section's heading that is no heading element.
	layoutFalseHeading = "false-heading"
	// layoutWideControl: a field's text control, or a figure's row, wider than the measure the stylesheet reads at, so
	// a few words stand in a box a screen wide, or a label and its value at opposite ends of one (page-layout/spacing).
	layoutWideControl = "wide-control"
	// layoutUnevenRows: the fields of one form at unequal gaps, or touching.
	layoutUnevenRows = "uneven-rows"
	// layoutBareSection: a section's heading that stands on the page's own background, on no surface of its own, so a
	// tab of several jobs reads as one long column (page-layout/sections).
	layoutBareSection = "bare-section"
)

// String renders a finding on one line for a log.
func (finding LayoutFinding) String() string {
	return finding.Kind + " " + finding.Selector + ": " + finding.Detail
}

// LayoutAudit measures the page's layout as it stands: the document's
// width against the viewport, every control and card inside it, fixed and
// sticky surfaces apart, single-line text uncut, controls at least a
// finger wide and tall, and text against its background at the readable
// contrast ratio (the level-AA thresholds). The measurements come from
// the browser's own geometry and computed styles; the script is owned
// here so the criteria never drift between pages.
func (browser *Browser) LayoutAudit(ctx context.Context) ([]LayoutFinding, error) {
	var encoded string
	if err := browser.Evaluate(ctx, layoutAuditScript(), &encoded); err != nil {
		return nil, err
	}
	var findings []LayoutFinding
	if err := json.Unmarshal([]byte(encoded), &findings); err != nil {
		return nil, fmt.Errorf("webui lane: layout audit answered %q: %w", encoded, err)
	}
	return findings, nil
}

// Viewport is one size a page state is captured and audited at.
type Viewport struct {
	Name          string
	Width, Height int
}

// ScreenViewports are the sizes every state is captured at: a desktop
// window and a phone.
var ScreenViewports = []Viewport{{"desktop", 1280, 800}, {"phone", 390, 844}}

// WalkViewports are the sizes the walks over every tab and every state capture at: the screen viewports and, between
// them, a wide window. A fault that grows with the window, a text field as wide as the screen, showed at none of the
// two: the walk's widest had been 1280 (page-baseline/states).
var WalkViewports = []Viewport{ScreenViewports[0], {"wide", 2560, 1440}, ScreenViewports[1]}

// StateFinding is a layout finding located at a captured state.
type StateFinding struct {
	Viewport, State string
	Finding         LayoutFinding
}

// String renders the finding with its state for a log.
func (finding StateFinding) String() string {
	return finding.Viewport + " " + finding.State + ": " + finding.Finding.String()
}

// ColourSchemes are the reader's schemes every state is captured under.
var ColourSchemes = []string{"dark", "light"}

// SetColorScheme emulates the reader's colour scheme ("dark" or "light")
// so a capture and its audit measure the page under each.
func (browser *Browser) SetColorScheme(ctx context.Context, scheme string) error {
	return browser.Call(ctx, "Emulation.setEmulatedMedia", map[string]any{
		"features": []map[string]string{{"name": "prefers-color-scheme", "value": scheme}},
	}, nil)
}

// SettleViewport sizes the page to the viewport and waits until it has
// painted and every finite transition has ended; perpetual spinners and
// deliberately paused animations do not hold it. It captures and audits
// nothing, for a leg that measures the page itself.
func SettleViewport(ctx context.Context, browser *Browser, viewport Viewport) error {
	if err := browser.SetViewport(ctx, viewport.Width, viewport.Height); err != nil {
		return err
	}
	if err := browser.Eventually(ctx, fmt.Sprintf("window.innerWidth === %d && window.innerHeight === %d", viewport.Width, viewport.Height)); err != nil {
		return err
	}
	return browser.Evaluate(ctx, `(async () => {
      await new Promise((settled) => requestAnimationFrame(() => requestAnimationFrame(settled)));
      for (;;) {
        const moving = document.getAnimations().filter((animation) =>
          Number.isFinite(animation.effect?.getComputedTiming().endTime) &&
          (animation.playState === "running" || animation.pending));
        if (!moving.length) return true;
        await Promise.all(moving.map((animation) => animation.finished.catch(() => {})));
      }
    })()`, nil)
}

// CaptureState sets the viewport, captures the page as it stands (into dir
// as <viewport>-<state>.png when dir is set) and audits its layout; the
// findings carry the viewport and state.
func CaptureState(ctx context.Context, browser *Browser, dir string, viewport Viewport, state string) ([]StateFinding, error) {
	if err := SettleViewport(ctx, browser, viewport); err != nil {
		return nil, err
	}
	if dir != "" {
		if err := clioptions.EnsureOutputDirectory(dir); err != nil {
			return nil, err
		}
		image, err := browser.Screenshot(ctx)
		if err != nil {
			return nil, err
		}
		if err := clioptions.WriteOutputFile(filepath.Join(dir, viewport.Name+"-"+state+".png"), image); err != nil {
			return nil, err
		}
	}
	measured, err := browser.LayoutAudit(ctx)
	if err != nil {
		return nil, err
	}
	findings := make([]StateFinding, 0, len(measured))
	for _, finding := range measured {
		findings = append(findings, StateFinding{Viewport: viewport.Name, State: state, Finding: finding})
	}
	return findings, nil
}

// TabBuilt is the wait for the tab named: its panel is the active one, its mount has ended and nothing is asked of the
// server (laneTabBuilt, which every page the lane opens holds). A walk of the tabs waits by it and by nothing of its
// own: a walk that read a tab once no request was in flight read the Agent tab half built three runs in ten.
func TabBuilt(tab string) string { return "laneTabBuilt(" + strconv.Quote(tab) + ")" }

// openPanel is the selector of a tab's panel while it is the open one.
const openPanel = "#panel-%s.active"

// TabOpen is the wait for the tab named to be the open one, built or not: for a test that reads a tab while it
// mounts, as one that holds the tab's reads open does. A test that reads what a tab shows waits by TabBuilt.
func TabOpen(tab string) string {
	return "!!document.querySelector(" + strconv.Quote(fmt.Sprintf(openPanel, tab)) + ")"
}

// CaptureStates walks every workbench tab and the model picker at each
// viewport under each colour scheme (a light state's name carries the
// "-light" suffix), audits each state's layout, and, with dir set, writes
// each state's capture there. The page is ready once the chat composer
// stands with no page error; a tab is captured once the shell reports no
// request in flight, as it then stands. It answers the states captured
// and every finding, and leaves the dark scheme emulated.
func CaptureStates(ctx context.Context, browser *Browser, dir string) (int, []StateFinding, error) {
	if err := browser.Eventually(ctx, `!!document.querySelector("#panel-chat.active .composer textarea") && window.overgo.errors.length === 0`); err != nil {
		return 0, nil, err
	}
	var tabs []string
	if err := browser.Evaluate(ctx, `[...document.querySelectorAll("#panels .panel")].map((panel) => panel.id.slice("panel-".length))`, &tabs); err != nil {
		return 0, nil, err
	}
	if len(tabs) == 0 {
		return 0, nil, errors.New("webui lane: the page mounted no tab")
	}
	states, pageErrors := 0, 0
	var findings []StateFinding
	capture := func(viewport Viewport, state string) error {
		measured, err := CaptureState(ctx, browser, dir, viewport, state)
		if err != nil {
			return err
		}
		states++
		findings = append(findings, measured...)
		return nil
	}
	for _, scheme := range ColourSchemes {
		if err := browser.SetColorScheme(ctx, scheme); err != nil {
			return states, findings, err
		}
		suffix := ""
		if scheme != ColourSchemes[0] {
			suffix = "-" + scheme
		}
		for _, viewport := range WalkViewports {
			for _, tab := range tabs {
				if err := browser.Evaluate(ctx, `location.hash = `+strconv.Quote(tab), nil); err != nil {
					return states, findings, err
				}
				// A tab is captured once it is built: its mount ended and nothing asked of the server.
				if err := browser.Eventually(ctx, TabBuilt(tab)); err != nil {
					return states, findings, fmt.Errorf("%s %s: %w", viewport.Name, tab, err)
				}
				mounted, err := mountErrors(ctx, browser, tab, &pageErrors)
				if err != nil {
					return states, findings, err
				}
				for _, detail := range mounted {
					findings = append(findings, StateFinding{Viewport: viewport.Name, State: tab + suffix, Finding: LayoutFinding{Kind: mountError, Selector: "#panel-" + tab, Detail: detail}})
				}
				if err := capture(viewport, tab+suffix); err != nil {
					return states, findings, err
				}
			}
			// The picker over the chat tab, closed again with Escape.
			if err := browser.Evaluate(ctx, `(() => { location.hash = "chat"; if (!document.querySelector(".topbar .card")) document.getElementById("model-pill").click(); return true; })()`, nil); err != nil {
				return states, findings, err
			}
			if err := browser.Eventually(ctx, `!!document.querySelector(".topbar .card .row .mono")`); err != nil {
				return states, findings, fmt.Errorf("%s picker: %w", viewport.Name, err)
			}
			if err := capture(viewport, "picker"+suffix); err != nil {
				return states, findings, err
			}
			if err := browser.Call(ctx, "Input.dispatchKeyEvent", map[string]any{"type": "keyDown", "key": "Escape", "windowsVirtualKeyCode": escapeVirtualKey}, nil); err != nil {
				return states, findings, err
			}
			if err := browser.Call(ctx, "Input.dispatchKeyEvent", map[string]any{"type": "keyUp", "key": "Escape", "windowsVirtualKeyCode": escapeVirtualKey}, nil); err != nil {
				return states, findings, err
			}
		}
	}
	return states, findings, browser.SetColorScheme(ctx, ColourSchemes[0])
}

// mountErrors answers the error banners a settled tab's panel shows and the
// page errors raised since the last check (seen counts those already read).
func mountErrors(ctx context.Context, browser *Browser, tab string, seen *int) ([]string, error) {
	var state struct {
		Banners []string `json:"banners"`
		Errors  []string `json:"errors"`
	}
	if err := browser.Evaluate(ctx, fmt.Sprintf(`({
  banners: [...document.querySelectorAll("#panel-%s .err-banner")].map((node) => "banner: " + node.textContent),
  errors: window.overgo.errors.slice(%d).map((message) => "page error: " + message),
})`, tab, *seen), &state); err != nil {
		return nil, err
	}
	*seen += len(state.Errors)
	return append(state.Banners, state.Errors...), nil
}

// CaptureSummary renders a capture walk's verdict on one line: the tabs
// that mounted with an error, the unlabelled controls, then every layout
// finding (unlabelled controls among them).
func CaptureSummary(states int, findings []StateFinding) string {
	failedTabs := map[string]bool{}
	layout, unlabelled := 0, 0
	for _, finding := range findings {
		switch finding.Finding.Kind {
		case mountError:
			failedTabs[finding.Finding.Selector] = true
		case layoutUnlabelled:
			unlabelled++
			layout++
		default:
			layout++
		}
	}
	return fmt.Sprintf("tab mount errors: %d; unlabelled controls: %d; captured %d states at %d viewports under %d colour schemes with %d layout findings", len(failedTabs), unlabelled, states, len(WalkViewports), len(ColourSchemes), layout)
}

// layoutAuditScript is the audit with its fault kinds named from the
// constants above. Controls are the native focusable elements; a
// scrollable strip's own overflow is by design and its children are not
// outside the viewport; an input inside its label is reached through the
// label; an ellipsis is a designed cut; disabled controls carry a
// designed dimming; the readable ratio is 4.5, or 3 for large text; the
// canvas paints white under a transparent body.
func layoutAuditScript() string {
	return strings.NewReplacer(
		"KIND_OVERFLOW", layoutOverflow, "KIND_OUTSIDE", layoutOutside, "KIND_OVERLAP", layoutOverlap,
		"KIND_CLIPPED", layoutClipped, "KIND_SMALL", layoutSmall, "KIND_CONTRAST", layoutContrast, "KIND_HEADER", layoutHeader,
		"KIND_UNLABELLED", layoutUnlabelled, "KIND_IGNORED_LABEL", layoutIgnoredLabel,
		"KIND_GLYPH", layoutGlyph, "KIND_SQUEEZED_ICON", layoutSqueezedIcon, "KIND_FLAT_HEADING", layoutFlatHeading, "KIND_GRADIENT", layoutGradient, "KIND_FADED", layoutFaded,
		"KIND_NO_TITLE", layoutNoTitle, "KIND_HEADING_SKIP", layoutHeadingSkip, "KIND_FALSE_HEADING", layoutFalseHeading,
		"KIND_BARE_SECTION", layoutBareSection, "KIND_WIDE_CONTROL", layoutWideControl, "KIND_UNEVEN_ROWS", layoutUnevenRows,
	).Replace(layoutAuditTemplate)
}

const layoutAuditTemplate = `(() => {
  const findings = [];
  const modal = document.querySelector("dialog:modal");
  const limit = 40;
  const minimumControl = 24;
  // The least a control's drawn icon is across, either way: half the control's own floor.
  const minimumIcon = 12;
  const readable = 4.5, readableLarge = 3;
  // The bound is per kind, so one kind's many findings never hide another's.
  const counts = {};
  const note = (kind, node, detail) => { counts[kind] = (counts[kind] || 0) + 1; if (counts[kind] <= limit) findings.push({ kind, selector: describe(node), detail }); };
  const describe = (node) => {
    const parts = [];
    for (let current = node, depth = 0; current && current.nodeType === 1 && depth < 3; current = current.parentElement, depth++) {
      let part = current.tagName.toLowerCase();
      if (current.id) part += "#" + current.id;
      else if (current.classList.length) part += "." + [...current.classList].slice(0, 2).join(".");
      parts.unshift(part);
    }
    return parts.join(" > ");
  };
  const visible = (node) => {
    // The modal's backdrop deliberately dims the inactive page. Its controls
    // cannot be operated until the modal closes and are audited then.
    if (modal && !modal.contains(node)) return false;
    // Closed details may retain old geometry/styles while their content is
    // skipped. Ask the browser whether the node actually has a visible box.
    if (!node.checkVisibility({ checkVisibilityCSS: true })) return false;
    const rect = node.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return false;
    const style = getComputedStyle(node);
    // A 50% inset clips the entire box. Screen-reader-only text remains in
    // the accessibility tree but cannot have a visual truncation/contrast fault.
    for (let current = node; current; current = current.parentElement) {
      if (getComputedStyle(current).clipPath === "inset(50%)") return false;
    }
    return style.visibility !== "hidden" && style.display !== "none";
  };
  const scrollable = (node) => {
    for (let current = node.parentElement; current; current = current.parentElement) {
      const style = getComputedStyle(current);
      if (["auto", "scroll"].includes(style.overflowX)) return true;
    }
    return false;
  };
  const width = window.innerWidth;
  if (document.documentElement.scrollWidth > width + 1) note("KIND_OVERFLOW", document.documentElement, "document " + document.documentElement.scrollWidth + "px wide in a " + width + "px viewport");
  // On a phone the content must begin within the first screen's upper part; a scrolled page has its content above.
  const phoneWidth = 520, headerShare = 0.35;
  const panels = document.getElementById("panels");
  if (panels && width <= phoneWidth) {
    const share = panels.getBoundingClientRect().top / window.innerHeight;
    if (share > headerShare) note("KIND_HEADER", panels, Math.round(share * 100) + "% of the first screen lies above the content");
  }
  // A control's accessible name: aria-label, labelledby text, a label, a title, or a button's or link's own content.
  const text = (node) => (node && node.textContent || "").trim();
  const named = (node) => {
    if ((node.getAttribute("aria-label") || "").trim() || (node.getAttribute("title") || "").trim()) return true;
    const labelledBy = (node.getAttribute("aria-labelledby") || "").split(/\s+/).filter(Boolean);
    if (labelledBy.some((id) => text(document.getElementById(id)))) return true;
    if (node.labels && [...node.labels].some((label) => text(label))) return true;
    if (node.tagName === "INPUT") return ["submit", "button", "reset"].includes(node.type) && node.value.trim() !== "";
    if (["SELECT", "TEXTAREA"].includes(node.tagName)) return false;
    return text(node) !== "" || [...node.querySelectorAll("img[alt], [aria-label]")].some((child) => (child.getAttribute("alt") || child.getAttribute("aria-label") || "").trim());
  };
  for (const node of document.querySelectorAll("div[aria-label], span[aria-label]")) {
    if (visible(node) && !node.getAttribute("role")) note("KIND_IGNORED_LABEL", node, "aria-label \"" + node.getAttribute("aria-label") + "\" on an element without a role");
  }
  const controls = [...document.querySelectorAll("button, a[href], input, select, textarea, [role=button]")].filter((node) => visible(node) && node.type !== "hidden");
  for (const node of controls) {
    const rect = node.getBoundingClientRect();
    if (!scrollable(node) && (rect.right > width + 1 || rect.left < -1)) note("KIND_OUTSIDE", node, "spans " + Math.round(rect.left) + ".." + Math.round(rect.right) + "px of " + width);
    const target = (node.closest("label") || node).getBoundingClientRect();
    if (!node.disabled && (target.width < minimumControl || target.height < minimumControl)) note("KIND_SMALL", node, Math.round(target.width) + "x" + Math.round(target.height) + "px");
    if (!named(node)) note("KIND_UNLABELLED", node, (node.getAttribute("placeholder") ? "placeholder \"" + node.getAttribute("placeholder") + "\" only" : "no name"));
    for (const icon of node.querySelectorAll("svg")) {
      const drawn = icon.getBoundingClientRect();
      if (visible(icon) && (drawn.width < minimumIcon || drawn.height < minimumIcon)) note("KIND_SQUEEZED_ICON", node, "its icon is drawn " + Math.round(drawn.width) + "x" + Math.round(drawn.height) + "px");
    }
  }
  for (const node of document.querySelectorAll(".card, .pill")) {
    const rect = node.getBoundingClientRect();
    if (visible(node) && !scrollable(node) && (rect.right > width + 1 || rect.left < -1)) note("KIND_OUTSIDE", node, "spans " + Math.round(rect.left) + ".." + Math.round(rect.right) + "px of " + width);
  }
  const surfaces = [...document.querySelectorAll("*")].filter((node) => visible(node) && ["fixed", "sticky"].includes(getComputedStyle(node).position));
  for (let i = 0; i < surfaces.length; i++) for (let j = i + 1; j < surfaces.length; j++) {
    if (surfaces[i].contains(surfaces[j]) || surfaces[j].contains(surfaces[i])) continue;
    const a = surfaces[i].getBoundingClientRect(), b = surfaces[j].getBoundingClientRect();
    const overlap = Math.min(a.right, b.right) - Math.max(a.left, b.left), overlapY = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (overlap > 1 && overlapY > 1) note("KIND_OVERLAP", surfaces[i], "overlaps " + describe(surfaces[j]) + " by " + Math.round(overlap) + "x" + Math.round(overlapY) + "px");
  }
  for (const node of document.querySelectorAll("*")) {
    if (!visible(node) || ["INPUT", "TEXTAREA", "SELECT"].includes(node.tagName)) continue;
    const style = getComputedStyle(node);
    // An ellipsis is drawn for a block's own line of text. A flex or a grid box draws none, whatever it is told: its
    // text is cut bare, as the operations line's count was on a phone, "eeds atten" for "1 needs attention".
    const ellipsis = style.textOverflow === "ellipsis" && !/flex|grid/.test(style.display);
    if (style.whiteSpace === "nowrap" && ["hidden", "clip"].includes(style.overflowX) && !ellipsis && node.scrollWidth > node.clientWidth + 1) {
      note("KIND_CLIPPED", node, node.scrollWidth + "px of text in " + node.clientWidth + "px");
    }
  }
  const channel = (value) => { const c = value / 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
  const parse = (color) => { const m = /rgba?\(([^)]+)\)/.exec(color); if (!m) return null; const p = m[1].split(",").map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const luminance = (c) => 0.2126 * channel(c.r) + 0.7152 * channel(c.g) + 0.0722 * channel(c.b);
  const backgroundOf = (node) => {
    for (let current = node; current; current = current.parentElement) {
      const style = getComputedStyle(current);
      const color = parse(style.backgroundColor);
      if (color && color.a > 0.99) return color;
      // A gradient paints its first stop behind the text nearest it.
      const stop = style.backgroundImage !== "none" ? parse(style.backgroundImage) : null;
      if (stop && stop.a > 0.99) return stop;
    }
    const ground = parse(getComputedStyle(document.body).backgroundColor);
    return ground && ground.a > 0.99 ? ground : { r: 255, g: 255, b: 255, a: 1 };
  };
  const hasText = (node) => [...node.childNodes].some((child) => child.nodeType === 3 && child.textContent.trim().length > 0);
  for (const node of document.querySelectorAll("body *")) {
    if (!hasText(node) || !visible(node)) continue;
    const style = getComputedStyle(node);
    if (node.closest("[disabled]") || Number(style.opacity) < 1) continue;
    const color = parse(style.color);
    if (!color) continue;
    const background = backgroundOf(node);
    const l1 = luminance(color), l2 = luminance(background);
    const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    const size = parseFloat(style.fontSize), weight = parseInt(style.fontWeight, 10) || 400;
    const threshold = size >= 24 || (size >= 18.66 && weight >= 700) ? readableLarge : readable;
    if (ratio < threshold) note("KIND_CONTRAST", node, ratio.toFixed(2) + ":1 at " + size + "px (" + style.color + " on " + JSON.stringify(background) + ")");
  }
  // The design floor. A control is marked by words or a drawn icon, never a lone text glyph; a heading
  // stands at least a fifth above the body; a fill is one colour; live text is dimmed by its colour.
  const glyphs = /^[←-⇿‹›■-◿☀-➿×\s]+$/;
  const glyphContent = (node, pseudo) => {
    const content = getComputedStyle(node, pseudo).content;
    return !!content && content !== "none" && content !== "normal" && glyphs.test(content.replace(/^"|"$/g, "").trim() || " x");
  };
  for (const node of [...controls, ...[...document.querySelectorAll("summary")].filter(visible)]) {
    if (glyphs.test(text(node)) || glyphContent(node, "::before") || glyphContent(node, "::after")) {
      note("KIND_GLYPH", node, "a text glyph marks the control: " + JSON.stringify(text(node) || getComputedStyle(node, "::after").content));
    }
  }
  const bodySize = parseFloat(getComputedStyle(document.body).fontSize), headingStep = 1.2;
  for (const node of document.querySelectorAll("h1, h2, .section-title")) {
    if (!visible(node)) continue;
    const size = parseFloat(getComputedStyle(node).fontSize);
    if (size < bodySize * headingStep) note("KIND_FLAT_HEADING", node, size + "px heading over " + bodySize + "px body");
  }
  for (const node of document.querySelectorAll("body *")) {
    if (visible(node) && getComputedStyle(node).backgroundImage.includes("gradient(")) note("KIND_GRADIENT", node, getComputedStyle(node).backgroundImage.slice(0, 80));
  }
  const readableOpacity = 0.75;
  for (const node of document.querySelectorAll("body *")) {
    if (!hasText(node) || !visible(node) || node.closest("[disabled], [aria-disabled=true]")) continue;
    let opacity = 1;
    for (let current = node; current; current = current.parentElement) opacity *= Number(getComputedStyle(current).opacity);
    if (opacity < readableOpacity) note("KIND_FADED", node, "text at " + opacity.toFixed(2) + " opacity");
  }
  // The outline of the open tab: one title, a level above its sections; no heading more than a level below the one
  // before it; and nothing drawn as a heading that is none. A dialog standing over the page is read by its own.
  const main = document.querySelector("main");
  if (main && document.querySelector("#panels .panel.active") && !modal) {
    const panel = document.querySelector("#panels .panel.active");
    const read = (node) => node.textContent.trim() && !node.closest("dialog") && (!node.closest(".panel") || panel.contains(node)) &&
      (node.classList.contains("sr-only") || node.checkVisibility({ checkVisibilityCSS: true }));
    const titles = [...main.querySelectorAll("h2")].filter(read);
    if (titles.length !== 1) note("KIND_NO_TITLE", main, titles.length + " titles: " + titles.map((node) => node.textContent.trim()).join(" | "));
    let level = 2;
    for (const node of main.querySelectorAll("h2, h3, h4, h5, h6")) {
      if (!read(node)) continue;
      const own = Number(node.tagName.slice(1));
      if (own > level + 1) note("KIND_HEADING_SKIP", node, "h" + own + " after h" + level);
      level = own;
    }
    // A section stands on a surface: some box between its heading and the page paints a fill that is not the page's.
    const fillOf = (node) => getComputedStyle(node).backgroundColor;
    const clear = "rgba(0, 0, 0, 0)";
    let page = clear;
    for (let current = main; current && page === clear; current = current.parentElement) page = fillOf(current);
    for (const node of panel.querySelectorAll("h3.section-title, h3.sub-title")) {
      if (!read(node)) continue;
      let surfaced = false;
      for (let current = node.parentElement; current && current !== main && !surfaced; current = current.parentElement) {
        surfaced = fillOf(current) !== clear && fillOf(current) !== page;
      }
      if (!surfaced) note("KIND_BARE_SECTION", node, JSON.stringify(node.textContent.trim().slice(0, 40)) + " stands on the page's own background");
    }
    // Widths: a field's text control and a figure's row keep within the measure, read from the stylesheet's own token
    // in the open tab's font. A table and a picture may use the whole width.
    const probe = document.createElement("div");
    probe.style.cssText = "position:absolute; visibility:hidden; width:var(--measure); height:0;";
    panel.append(probe);
    // The measure counts characters, so it is read in each control's own font: a field set in the monospace reads
    // as many characters as one set in the sans, in more pixels.
    const measured = (node) => { probe.style.font = getComputedStyle(node).font; return probe.getBoundingClientRect().width; };
    for (const node of panel.querySelectorAll("input.text, select.text, textarea.text, .control input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=file]), .control select, .control textarea, .stat")) {
      // The message box takes the conversation's own width, which the front view sets.
      if (!visible(node) || node.closest(".composer")) continue;
      const wide = node.getBoundingClientRect().width, measure = measured(node);
      if (measure > 0 && wide > measure + 1) note("KIND_WIDE_CONTROL", node, Math.round(wide) + "px in a measure of " + Math.round(measure) + "px");
    }
    probe.remove();
    // Rhythm: the fields that stand under one another in one form are evenly spaced and never touch.
    for (const form of panel.querySelectorAll(".control-grid, .schema-form, .workflow-form")) {
      const columns = new Map();
      for (const row of form.querySelectorAll(":scope > .control, :scope > label.control")) {
        if (!visible(row)) continue;
        const box = row.getBoundingClientRect(), key = Math.round(box.left);
        columns.set(key, [...(columns.get(key) || []), box]);
      }
      for (const boxes of columns.values()) {
        const gaps = boxes.slice(1).map((box, index) => Math.round(box.top - boxes[index].bottom));
        if (gaps.some((gap) => gap <= 0) || new Set(gaps).size > 1) note("KIND_UNEVEN_ROWS", form, "rows " + gaps.join(", ") + "px apart");
      }
    }
    for (const node of main.querySelectorAll(".section-title, .sub-title, .tab-title")) {
      if (!/^H[1-6]$/.test(node.tagName)) note("KIND_FALSE_HEADING", node, node.tagName.toLowerCase() + " drawn as a heading");
    }
  }
  return JSON.stringify(findings);
})()`
