package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// A direct shot either follows the previous take or starts independently
// from a fixed video reference. Changing an earlier take only affects the former.
type clipStart struct {
	Reference artifact.ID `json:"reference,omitzero"`
	Draft     bool        `json:"draft,omitzero"`
}

type extension struct {
	Chain    *chainLimits `json:"chain,omitzero" says:"Bounded native continuations from this take."`
	Revision int          `json:"revision"`
	Take     int          `json:"take,omitzero" says:"The shown take, starting at 1. Omit with shot to use imported footage."`
	Method   string       `json:"method" says:"native continues the saved end, reference starts a new shot. Resume a paused chain with resume, or approve its shown take and continue with approve."`
	Prompt   string       `json:"prompt"`
	Frames   int          `json:"frames" says:"Total generated frames including any repeated opening."`
	Draft    bool         `json:"draft,omitzero" says:"A reference restart without refinement or a saved tail."`
}

type extensionGrid struct {
	FPS     int   `json:"fps"`
	Overlap int   `json:"overlap"`
	Frames  []int `json:"frames"`
}

func shotLengths() extensionGrid {
	l := limitsNow()
	g := extensionGrid{FPS: l.FramesPerSecond.count(), Overlap: l.HeldFrames.count()}
	for frames := l.ShortestClipFrames.count(); frames <= l.LongestClipFrames.count(); frames += l.ClipFramesStep.count() {
		g.Frames = append(g.Frames, frames)
	}
	return g
}

// A saved end describes the original last frame, even after a trim.
func (f *Film) restartReason(t *Take) string {
	r := t.Inputs
	switch {
	case r == nil || r.Model == "":
		return "No saved generation inputs."
	case r.Preset == "draft":
		return "Draft takes cannot save a tail."
	case !r.SaveTail || !t.Tail.Valid():
		return "No saved tail."
	case t.To != 0 && t.To != t.Frames:
		return "The cut ends before the saved tail."
	case r.Engine != shotEngine || r.FPS != limitsNow().FramesPerSecond.count() || r.Frames != t.Frames ||
		r.DrivingAudio.Valid() || f.Models.Film != "" && f.Models.Film != shotEngine && f.Models.Film != r.Model:
		return "The saved tail is incompatible with this shot or recipe."
	}
	if _, err := media.Ref2VADrift(t.Drift); err != nil {
		return "Invalid or missing drift values. " + err.Error()
	}
	return ""
}

func (st *Studio) restartReason(ctx context.Context, f *Film, t *Take) string {
	if why := f.restartReason(t); why != "" {
		return why
	}
	d, ok, err := st.Store.Artifact(ctx, t.Tail)
	if err != nil {
		return "Cannot inspect the saved tail. " + err.Error()
	}
	if !ok || d.MediaType != "application/octet-stream" || d.Size == 0 {
		return "The saved tail is missing or incompatible."
	}
	ok, err = st.Store.HasContent(ctx, t.Tail)
	if err != nil {
		return "Cannot read the saved tail. " + err.Error()
	}
	if !ok {
		return "The saved tail is unavailable."
	}
	return ""
}

func (f *Film) directRequest(sc *Scene, n int) (shotRequest, error) {
	shot := &sc.Shots[n]
	source := shot.FromClip
	r := videoRequest(f.Models.Film)
	if source.Reference.Valid() {
		if sc.continues(n) {
			return r, errors.New("a reference restart opens with a cut")
		}
		r.Video, r.PlatosKey = source.Reference, false
		if source.Draft {
			r.Preset = "draft"
		}
	} else {
		if !sc.continues(n) || source.Draft {
			return r, errors.New("a native continuation needs the previous shot and final quality")
		}
		before, err := f.shows(sc, n-1)
		if err != nil {
			return r, err
		}
		if why := f.restartReason(before); why != "" {
			return r, errors.New(why)
		}
		// Reuse the exact recipe, canvases and prepared references. Video
		// and location references belong only to the first shot.
		r = *before.Inputs
		r.Seed, r.Video, r.LocationReference = 0, artifact.ID{}, artifact.ID{}
		r.continueFrom(before)
	}
	r.SaveTail, r.Prompt = !source.Draft, shot.Prompt
	frames, err := f.clipFrames(sc, n)
	r.Frames = frames
	return r, err
}

func (r *shotRequest) continueFrom(before *Take) {
	r.Mode, r.Tail, r.Overlap, r.Drift = "continue", before.Tail, limitsNow().HeldFrames.count(), before.Drift
}

func (st *Studio) startExtension(ctx context.Context, ask askMake) error {
	f, err := st.Film(ctx, ask.Film)
	if err != nil {
		return err
	}
	if ask.Extend.Chain != nil || ask.Extend.Method == "resume" || ask.Extend.Method == "approve" {
		return st.startChain(ctx, f, ask)
	}
	p, err := st.planExtension(ctx, f, ask)
	if err != nil {
		return err
	}
	return st.start(ctx, ask, f.Revision, func(ctx context.Context, say func(string)) error {
		say(Filming + ": " + p.shot)
		take, err := p.draw(ctx, st)
		if err != nil {
			return err
		}
		save := func(now *Film) error {
			if now.Revision != f.Revision {
				return ErrChanged
			}
			if !p.alternate {
				now.Script = f.Script
			}
			now.Takes[p.shot] = append(now.Takes[p.shot], take)
			return nil
		}
		if p.alternate {
			return st.record(ctx, ask.Film, save)
		}
		_, err = st.Change(ctx, ask.Film, save)
		return err
	})
}

type plannedExtension struct {
	shot, asked string
	source      artifact.ID
	request     shotRequest
	alternate   bool
}

func (p *plannedExtension) draw(ctx context.Context, st *Studio) (Take, error) {
	take, err := st.drawTake(ctx, p.request)
	take.Asked, take.Parent = p.asked, p.source
	return take, err
}

// Plan against a private film snapshot. The new shot is published with its take.
func (st *Studio) planExtension(ctx context.Context, f *Film, ask askMake) (*plannedExtension, error) {
	e := ask.Extend
	if f.Revision != e.Revision {
		return nil, ErrChanged
	}
	if f.Production.Mode != movie || ask.Branch != nil || ask.Output != nil || ask.Preview != 0 || ask.Until != "" ||
		strings.TrimSpace(e.Prompt) == "" || !slices.Contains(shotLengths().Frames, e.Frames) {
		return nil, errors.New("choose a movie, prompt and supported shot length")
	}
	defer f.listing()()
	var err error
	var sc *Scene
	var at int
	source := f.Production.Footage
	if ask.Shot == "" {
		if !source.Valid() || e.Take != 0 {
			return nil, errors.New("choose imported footage")
		}
	} else {
		sc, at, err = f.Script.Shot(ask.Shot)
		if err != nil {
			return nil, err
		}
		takes := f.Takes[ask.Shot]
		before, err := f.shows(sc, at)
		if err != nil {
			return nil, fmt.Errorf("keep the source take before extending it: %w", err)
		}
		if e.Take < 1 || e.Take > len(takes) || before != &takes[e.Take-1] {
			return nil, errors.New("keep the source take before extending it")
		}
		if e.Method == "native" {
			if why := st.restartReason(ctx, f, before); why != "" {
				return nil, errors.New(why)
			}
		}
		source = before.Clip
		at++
	}
	start := &clipStart{Draft: e.Draft}
	shot := Shot{FromClip: start, Opens: ByCut, Action: e.Prompt, Prompt: e.Prompt}
	usable := e.Frames
	switch {
	case e.Method == "reference":
		start.Reference = source
	case e.Method == "native" && sc != nil && !e.Draft:
		shot.Opens = InTake
		usable -= limitsNow().HeldFrames.count()
	default:
		return nil, errors.New("choose a reference restart or a final native continuation")
	}
	shot.Seconds = float64(usable) / limitsNow().FramesPerSecond.Value
	// A second ending belongs beside the first one. Never splice a new
	// shot between an existing continuation and its source.
	alternate := sc != nil && sc.hasEnding(at, source)
	if alternate {
		shot.ID = sc.Shots[at].ID
		sc.Shots[at] = shot
	} else {
		shot.ID = f.nextShotID()
		if sc == nil {
			scene := Scene{ID: shot.ID, Chapter: 1}
			if last := len(f.Script.Scenes) - 1; last >= 0 {
				scene.Chapter = f.Script.Scenes[last].Chapter
			}
			f.Script.Scenes = append(f.Script.Scenes, scene)
			sc = &f.Script.Scenes[len(f.Script.Scenes)-1]
		}
		sc.Shots = slices.Insert(sc.Shots, at, shot)
	}
	request, err := f.shotRequest(sc, at)
	if err != nil {
		return nil, err
	}
	asked, err := digest(request)
	if err != nil {
		return nil, err
	}
	request.Seed = f.seed(shot.ID)
	for _, other := range f.Takes[shot.ID] {
		request.Seed = max(request.Seed, other.Seed+1)
	}
	return &plannedExtension{shot.ID, asked, source, request, alternate}, nil
}

// Reserve IDs from the whole script once, including scenes without
// takes. Repeated extensions otherwise rescan every shot for each ID.
func (f *Film) nextShotID() string {
	used := make(map[string]bool, len(f.Takes))
	for _, scene := range f.Script.Scenes {
		used[scene.ID] = true
		for _, shot := range scene.Shots {
			used[shot.ID] = true
		}
	}
	for i := 1; ; i++ {
		id := fmt.Sprintf("shot-%d", i)
		if !used[id] && len(f.Takes[id]) == 0 {
			return id
		}
	}
}

func (sc *Scene) hasEnding(at int, source artifact.ID) bool {
	return sc.continues(at) || at < len(sc.Shots) && sc.Shots[at].FromClip != nil && sc.Shots[at].FromClip.Reference == source
}

// Only a preplanned continuation changes how its source is drawn.
func (sc *Scene) leads(n int) bool {
	return sc.continues(n+1) && sc.Shots[n+1].FromClip == nil
}
