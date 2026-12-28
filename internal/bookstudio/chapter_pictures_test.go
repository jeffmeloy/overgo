package bookstudio

import (
	"encoding/json"
	"fmt"
	"image"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// Paths are relative to bookstudio. SHA covers file bytes, DiagnosticSHA
// covers the seam_diagnostic object re-encoded by encoding/json via any.
// Match the selected attempt, parent, context_path and seam_video_path in
// project order. The seam_test results retain an old take's diagnostic.
// The four replacement takes and their parent match seam_test.json by SHA.
// SGUN's three labels come from the keyed seams in sgun_chain_metrics.json.
// A warning is a machine hint, never independent confirmation of a fault.
type storedSeams struct {
	Sources []struct {
		Path, SHA, Stale string
		Diagnostics      []string
	}
	Labels []struct {
		DiagnosticSHA, VideoSHA, Take, Status string
		Join                                  int
		Events                                []struct {
			Frame int
			Kind  string
		}
		Copies []string
	}
	Clips []struct {
		Path, SHA, Group, Parent, Kind string
		Join, Out                      int
		Measures                       [][2]int
	}
}

type jumpCounts struct {
	pairs, warnings, picture, light  int
	still, review                    int
	joins, flagged, cuts, abruptCuts int
}

type changeRange struct{ lo, hi shift }

func (r *changeRange) add(s shift) {
	r.lo.picture = min(r.lo.picture, s.picture)
	r.hi.picture = max(r.hi.picture, s.picture)
	r.lo.light = min(r.lo.light, s.light)
	r.hi.light = max(r.hi.light, s.light)
}

func (r changeRange) String() string {
	return fmt.Sprintf("picture %.6f..%.6f light %.6f..%.6f", r.lo.picture, r.hi.picture, r.lo.light, r.hi.light)
}

func checkPlantedStep(t *testing.T) {
	t.Helper()
	// Reverse two greys without changing their mean. Move only the
	// boundary label over the same pixels. The jump follows its frame.
	frames := make([]image.Image, 24)
	for i := range frames {
		a, b := byte(30+i), byte(180+i)
		if i >= 12 {
			a, b = b, a
		}
		frames[i] = &image.Gray{Pix: []byte{a, b}, Stride: 2, Rect: image.Rect(0, 0, 2, 1)}
	}
	planted := shifts(frames)
	inside := readPictures(planted[:6], planted[6:], "continuation")
	join := readPictures(planted[:12], planted[12:], "continuation")
	cut := readPictures(planted[:12], planted[12:], "cut")
	if inside.Join == nil || inside.Join.jump() || len(inside.Jumps) != 1 || inside.Jumps[0].Frame != 6 || !inside.Jumps[0].PictureJump || inside.Jumps[0].LightJump ||
		join.Join == nil || !join.Join.jump() || join.Join.Frame != 0 || len(join.Jumps) != 0 || cut.Cut == nil || !cut.Cut.jump() || cut.Join != nil || len(cut.Jumps) != 0 {
		t.Fatalf("misplaced planted step: within %+v, join %+v, cut %+v", inside, join, cut)
	}
	t.Log("planted picture step detected at frame 12, counted once under each placement")
}

func TestStoredClipJumpSeparationAndSeamFixtures(t *testing.T) {
	t.Parallel()
	checkPlantedStep(t)
	raw := testcheck.Must(os.ReadFile("testdata/clip_jumps.json"))(t)
	if artifact.SHA256Hex(raw) != "edf693fe109018f2b1f239ed86db7ea1064944cc73cbde3411ef294b24cf93fc" {
		t.Fatal("stored v14 measurements changed")
	}
	var data storedSeams
	testcheck.NoError(t, json.Unmarshal(raw, &data))
	// The two later item15 reviews copy the same ten diagnostic objects.
	diagnostics := map[string]int{}
	n, stale := 0, 0
	for _, s := range data.Sources {
		if strings.Contains(s.Path, "item15_session") || strings.Contains(s.Path, "sgun_chain") {
			continue
		}
		for _, d := range s.Diagnostics {
			n++
			if d == s.Stale {
				stale++
				continue
			}
			diagnostics[d]++
		}
	}
	if n != 36 || stale != 1 || len(diagnostics) != 10 {
		t.Fatalf("%d diagnostics, %d stale, %d unique", n, stale, len(diagnostics))
	}
	labels := map[string]int{}
	copies, hints := 0, 0
	for i, l := range data.Labels {
		if _, exists := labels[l.VideoSHA]; exists || len(l.Copies) == 0 || l.Join != 24 || (l.Status == "warning") != (len(l.Events) > 0) {
			t.Fatalf("ambiguous preview %+v", l)
		}
		labels[l.VideoSHA] = i
		copies += len(l.Copies)
		if !strings.HasPrefix(l.Take, "sgun_") {
			if diagnostics[l.DiagnosticSHA] == 0 {
				t.Fatal("unbound diagnostic", l.Take)
			}
			delete(diagnostics, l.DiagnosticSHA)
		}
	}
	if len(diagnostics) != 0 || copies != 17 || len(labels) != 13 {
		t.Fatalf("%d unbound, %d paths, %d distinct previews", len(diagnostics), copies, len(labels))
	}

	// FFmpeg 9.1, media.DecodeVideoFileAt, 24 fps, 96x54, area/centre.
	// Pairs hold the sum of absolute RGB differences and maximum absolute
	// channel sum change (8-bit units). First pair is the incoming edge
	// or zero. Use retained shots, trimming 71 tail frames on ch1-sc3-sh01.
	// Preview Parent identifies the incoming source.
	const channel = 96 * 54 * 255
	byPath := map[string][]shift{}
	seen := map[string]bool{}
	type summary struct {
		jumpCounts
		frames            int
		join, cut, within changeRange
	}
	groups := map[string]*summary{}
	for _, c := range data.Clips {
		if seen[c.SHA] || !artifact.ValidHexDigest(c.SHA) {
			t.Fatal("duplicate or invalid sample", c.Path)
		}
		seen[c.SHA] = true
		changes := make([]shift, len(c.Measures))
		for i, m := range c.Measures {
			changes[i] = shift{float64(m[0]) / (3 * channel), float64(m[1]) / channel}
		}
		byPath[c.Path] = changes
		g := groups[c.Group]
		if g == nil {
			empty := changeRange{lo: shift{1, 1}}
			g = &summary{join: empty, cut: empty, within: empty}
			groups[c.Group] = g
		}
		read := func(left, right []shift, kind string) ShotPictures {
			r := readPictures(left, right, kind)
			if r.Join != nil {
				g.joins++
				g.join.add(right[0])
				if r.Join.jump() {
					g.flagged++
				}
			}
			if r.Cut != nil {
				g.cuts++
				g.cut.add(right[0])
				if r.Cut.jump() {
					g.abruptCuts++
				}
			}
			g.pairs += r.Frames - 1
			g.frames += r.Frames
			for _, s := range right[1:] {
				g.within.add(s)
			}
			for _, event := range r.Jumps {
				g.warnings++
				if event.PictureJump {
					g.picture++
				}
				if event.LightJump {
					g.light++
				}
			}
			g.still += r.Still
			if r.ReviewStill {
				g.review++
				t.Logf("%s: review stills %d/%d (%.2f%%)", c.Path, r.Still, r.Frames, 100*r.StillShare)
			}
			return r
		}
		if c.Group == "preview" {
			i, ok := labels[c.SHA]
			l := data.Labels[i]
			if !ok || !slices.Contains(l.Copies, c.Path) || len(changes) != 72 || l.Join != c.Join || !strings.HasSuffix(c.Parent, "/"+strings.TrimSuffix(l.Take, ".mp4")+".mp4") || byPath[c.Parent] == nil {
				t.Fatal("unmatched seam", c.Path)
			}
			delete(labels, c.SHA)
			before, after := changes[:l.Join], changes[l.Join:]
			read(nil, before, "")
			r := read(before, after, "continuation")
			for _, e := range l.Events {
				if e.Frame <= l.Join || !slices.ContainsFunc(r.Jumps, func(j frameChange) bool {
					return j.Frame+l.Join == e.Frame && (e.Kind == "brightness_step" && j.LightJump || e.Kind == "pixel_jump" && j.PictureJump)
				}) {
					t.Fatalf("%s: missed hint %+v: %+v", c.Path, e, r)
				}
				hints++
			}
			continue
		}
		left := byPath[c.Parent]
		if len(left) != c.Join {
			t.Fatal("wrong predecessor", c.Path)
		}
		kind := c.Kind
		if kind == "continuous_latent" {
			kind = "continuation"
		}
		r := read(left, changes, kind)
		// master_rebuild_2 lighting_state and the selected prompt both
		// ask for the streetlamps to go out instantly. Keep the warning
		// visible without treating that direction as a fault label.
		if strings.HasSuffix(c.Path, "/ch1-sc3-sh04/take-01-a876.mp4") {
			if len(r.Jumps) != 1 || r.Jumps[0].Frame != 33 || r.Jumps[0].PictureJump || !r.Jumps[0].LightJump {
				t.Fatalf("scripted blackout: %+v", r)
			}
			t.Logf("scripted blackout: %+v", r.Jumps[0])
		}
		if c.Group == "variants" && c.Join > 0 && (len(r.Jumps) != 1 || r.Jumps[0].Frame != 7) {
			t.Fatalf("replacement %s: %+v", c.Path, r)
		}
	}
	if len(labels) != 0 || hints != 5 {
		t.Fatalf("%d unmeasured previews, %d warning events", len(labels), hints)
	}
	want := map[string]jumpCounts{
		"preview":  {910, 6, 6, 4, 13, 2, 13, 0, 0, 0},
		"selected": {7510, 6, 5, 4, 56, 0, 10, 0, 11, 11},
		"variants": {1683, 4, 4, 1, 0, 0, 4, 0, 0, 0},
		"chain":    {1242, 2, 2, 1, 0, 0, 3, 0, 0, 0},
		"paw":      {2721, 5, 5, 0, 16, 0, 7, 2, 0, 0},
	}
	for name, w := range want {
		g := groups[name]
		if g == nil || g.jumpCounts != w {
			t.Fatalf("%s: %+v, want %+v", name, g, w)
		}
		t.Logf("%s: joins %d/%d %s, within %d/%d %s (picture %d, light %d), still %d/%d frames (%.2f%%)", name, g.flagged, g.joins, g.join, g.warnings, g.pairs, g.within, g.picture, g.light, g.still, g.frames, 100*float64(g.still)/float64(g.frames))
		if g.cuts > 0 {
			t.Logf("deliberate cuts %d/%d %s", g.abruptCuts, g.cuts, g.cut)
		}
	}
}
