package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"hash/crc32"
	"reflect"
	"slices"
	"strconv"
	"strings"
)

// What is made for a film.
const (
	Planning  = "script"   // who and what is in the film, and what happens in which shot
	Writing   = "words"    // what happens in a shot
	Drawing   = "pictures" // of a person in an outfit, of a place or of a prop
	Recording = "voices"   // the recordings that everything a voice says is spoken after
	Reading   = "lines"    // the lines that are heard while nobody on screen says them
	Filming   = "shots"
	Checking  = "checks" // of takes
	Cutting   = "film"
)

// stages are in the order they are made in.
var stages = []string{Planning, Writing, Drawing, Recording, Reading, Filming, Checking, Cutting}

// stage is the number of a stage, of the last without a name.
func stage(name string) (int, error) {
	n := len(stages) - 1
	if name != "" {
		n = slices.Index(stages, name)
	}
	if n < 0 {
		return n, fmt.Errorf("%q is no stage of a film: %s", name, strings.Join(stages, ", "))
	}
	return n, nil
}

// Step is one thing that a film needs and does not have.
type Step struct {
	Stage  string `json:"stage"`
	Name   string `json:"name"`           // for a person to read
	Waits  string `json:"waits,omitzero"` // why it cannot be made yet
	key    string // other than that of every other step, also of the same one after a change of the script
	visual RenderWork
	among  string // the stage it is made in the middle of, when that is not its own
	// do makes it from a film that is its own to change, and gives how to record it in the film as it is by then.
	do func(ctx context.Context, st *Studio, film *Film, say func(string)) (record func(*Film) error, err error)
}

// A recording is a performance, not a prompt for screenplay adaptation. Never send it or a reading through
// the movie pipeline, even if the project still has a storyboard from an earlier mode.
func (f *Film) movieReady() error {
	if f.Production.Mode != "" && f.Production.Mode != movie {
		return errors.New("avatar projects can preview a selected passage or recording in the presenter card")
	}
	if !f.Book.Valid() && len(f.Script.Scenes) == 0 {
		return errors.New("add a book in Project Settings or supply a storyboard to make a movie")
	}
	return nil
}

// Steps lists what a film needs now, in the order it is made: all of it, or only what one shot needs. What a script or a
// recording changes shows only once it is made, so the list grows on the way.
func (f *Film) Steps(only string) ([]Step, error) {
	return f.steps(only, (*Studio).Chat)
}

type writerFor func(*Studio, string) Ask

func (f *Film) steps(only string, writer writerFor) ([]Step, error) {
	if f.Production.Mode == followAudio && only == "" {
		_, steps, err := f.recorded()
		return steps, err
	}
	if err := f.movieReady(); err != nil {
		return []Step{{Stage: Planning, Name: f.Script.Title, Waits: err.Error()}}, nil
	}
	defer f.listing()()
	var steps []Step
	listed := map[[4]string]bool{}
	add := func(each ...Step) {
		for _, step := range each {
			if id := [4]string{step.Stage, step.Name, step.Waits, step.key}; !listed[id] {
				listed[id] = true
				steps = append(steps, step)
			}
		}
	}
	if len(f.Script.Scenes) == 0 {
		return []Step{f.planning(writer)}, nil
	}
	// Run skips a failed or unavailable step. For a whole book, expose
	// only the writing until the complete script can be reviewed. This
	// also saves preparing every earlier shot again as each is written.
	wholeBook := only == "" && f.Book.Valid()
	for _, scene := range f.Script.Scenes {
		for n := range scene.Shots {
			shot := &scene.Shots[n]
			if shot.Action != "" || only != "" && only != shot.ID {
				continue
			}
			step, err := f.writing(shot, writer)
			if err != nil {
				return nil, err
			}
			add(step)
		}
	}
	if wholeBook && len(steps) > 0 {
		return steps, nil
	}
	stops := map[string]string{}
	for _, finding := range Stops(f.Script.Review()) {
		if wholeBook {
			add(Step{Stage: Writing, Name: cmp.Or(finding.Shot, f.Script.Title), Waits: finding.String()})
		} else {
			stops[finding.Shot] = finding.String()
		}
	}
	if wholeBook && len(steps) > 0 {
		return steps, nil
	}
	for i := range f.Script.Scenes {
		scene := &f.Script.Scenes[i]
		for n := range scene.Shots {
			shot := &scene.Shots[n]
			if shot.Action == "" || only != "" && only != shot.ID {
				continue
			}
			stop := stops[shot.ID]
			if stop == "" {
				stop = stops[""] // about the whole script
			}
			if stop != "" {
				add(Step{Stage: Filming, Name: shot.ID, Waits: stop})
				continue
			}
			for _, prepare := range []func(*Scene, int) ([]Step, error){f.drawing, f.recording, f.filming} {
				needed, err := prepare(scene, n)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", shot.ID, err)
				}
				add(needed...)
			}
		}
	}
	place := func(s Step) int { return slices.Index(stages, cmp.Or(s.among, s.Stage)) }
	slices.SortStableFunc(steps, func(a, b Step) int { return place(a) - place(b) })
	if only != "" {
		return steps, nil
	}
	cut, err := f.cutting(slices.ContainsFunc(steps, func(s Step) bool { return s.Stage != Checking }))
	return append(steps, cut...), err
}

// planning is the step that makes a script of the film's book.
func (f *Film) planning(writer writerFor) Step {
	if f.Models.Write == "" {
		return Step{Stage: Planning, Name: f.Script.Title, Waits: noWriter}
	}
	return Step{Stage: Planning, Name: f.Script.Title, key: Planning, do: func(ctx context.Context, st *Studio, film *Film, say func(string)) (func(*Film) error, error) {
		text, _, err := st.file(ctx, film.Book)
		if err != nil {
			return nil, err
		}
		book, err := ReadBook(string(text))
		if err != nil {
			return nil, err
		}
		wishes := Wishes{Title: film.Script.Title, Look: film.Script.Look, Notes: film.Script.Notes, Shots: film.Shots}
		script, err := Outline(ctx, book, wishes, writer(st, film.Models.Write), say)
		if err != nil {
			return nil, err
		}
		return func(now *Film) error {
			if len(now.Script.Scenes) > 0 {
				return ErrChanged
			}
			planned := *script
			planned.Title, planned.Look, planned.Notes = now.Script.Title, now.Script.Look, now.Script.Notes
			now.Script = planned
			return nil
		}, nil
	}}
}

const noWriter = "no model is chosen that writes"

// writing is the step that writes a planned shot.
func (f *Film) writing(shot *Shot, writer writerFor) (Step, error) {
	planned := *shot
	if f.Models.Write == "" {
		return Step{Stage: Writing, Name: shot.ID, Waits: noWriter}, nil
	}
	plan, err := digest(planned)
	return Step{Stage: Writing, Name: shot.ID, key: Writing + plan, do: func(ctx context.Context, st *Studio, film *Film, say func(string)) (func(*Film) error, error) {
		scene, n, err := film.Script.Shot(planned.ID)
		if err != nil {
			return nil, err
		}
		if err := film.Script.write(ctx, writer(st, film.Models.Write), say, scene, n, ""); err != nil {
			return nil, err
		}
		return rewritten(planned, scene.Shots[n]), nil
	}}, err
}

// making is the step that makes a picture or a recording from a request, nothing when the film has it. An error is what
// the request waits for.
func (f *Film) making(stage, key, name string, request any, waits error, do func(context.Context, *Studio) (Made, error)) ([]Step, error) {
	made := f.Made[key]
	if made.given() {
		return nil, nil
	}
	if waits != nil {
		return []Step{{Stage: stage, Name: name, Waits: waits.Error()}}, nil
	}
	asked, err := digest(request)
	if err != nil || made.Asked == asked {
		return nil, err
	}
	return []Step{{Stage: stage, Name: name, key: key + asked, do: func(ctx context.Context, st *Studio, _ *Film, _ func(string)) (func(*Film) error, error) {
		made, err := do(ctx, st)
		if err != nil {
			return nil, err
		}
		made.Asked = asked
		return func(now *Film) error {
			if now.Made[key].given() {
				return ErrChanged
			}
			now.Made[key] = made
			return nil
		}, nil
	}}}, nil
}

// drawing lists the pictures that shot n of a scene sends and the film does not have, none once a person chose its take.
func (f *Film) drawing(scene *Scene, n int) ([]Step, error) {
	if kept := f.kept(scene.Shots[n].ID); kept != nil {
		return nil, nil
	}
	brief, err := f.Script.Brief(scene, n)
	if err != nil {
		return nil, err
	}
	var steps []Step
	needed := brief.Pictures
	for _, picture := range brief.Pictures {
		if first := f.redrawnFrom(picture); first != (Picture{}) {
			needed = append(needed, first)
		}
	}
	for _, picture := range needed {
		request, waits := f.pictureRequest(picture)
		step, err := f.making(Drawing, picture.key(), f.Script.pictureName(picture), request, waits, func(ctx context.Context, st *Studio) (Made, error) {
			return st.draw(ctx, request)
		})
		if err != nil {
			return nil, err
		}
		if len(step) > 0 {
			step[0].visual = request.work()
		}
		steps = append(steps, step...)
	}
	return steps, nil
}

// recording lists the voices and the lines that shot n of a scene needs recorded.
func (f *Film) recording(scene *Scene, n int) ([]Step, error) {
	brief, err := f.Script.Brief(scene, n)
	if err != nil {
		return nil, err
	}
	lines, err := f.narration(&scene.Shots[n])
	if err != nil {
		return nil, err
	}
	if kept := f.kept(scene.Shots[n].ID); kept != nil {
		brief.Voices = nil
	} else if line := brief.performance; line != nil && !f.Made[line.key].given() {
		lines = append(lines, *line)
	}
	var voices []*Voice
	for _, id := range brief.Voices {
		voices = append(voices, f.Script.voice(id))
	}
	for _, line := range lines {
		if brief.performance == nil || line.voice.Preset == "" {
			voices = append(voices, line.voice)
		}
	}
	var steps []Step
	record := func(stage, key, name string, request speechRequest, waits error) error {
		step, err := f.making(stage, key, name, request, waits, func(ctx context.Context, st *Studio) (Made, error) {
			return st.speak(ctx, request)
		})
		steps = append(steps, step...)
		return err
	}
	for _, voice := range voices {
		request, waits := f.voiceRequest(voice)
		if err := record(Recording, voiceKey(voice.ID), voice.Name, request, waits); err != nil {
			return nil, err
		}
	}
	for _, line := range lines {
		request, waits := f.lineRequest(line)
		if err := record(Reading, line.key, fmt.Sprintf("%s: %q", scene.Shots[n].ID, line.beat.Line), request, waits); err != nil {
			return nil, err
		}
	}
	return steps, nil
}

// asked is the digest of how shot n of a scene is drawn. An error is what it waits for.
func (f *Film) asked(scene *Scene, n int) (string, error) {
	id := scene.Shots[n].ID
	if known, ok := f.asks[id]; ok {
		return known.digest, known.waits
	}
	request, err := f.shotRequest(scene, n)
	asked := ""
	if err == nil {
		asked, err = digest(request)
	}
	if f.asks != nil {
		f.asks[id] = ask{visual: request.work(request.Frames), digest: asked, waits: err}
	}
	return asked, err
}

// filming lists the take that shot n of a scene needs, or the checks of those it has. A take that a person chose is checked
// only as long as it is one of the shot as it is now.
func (f *Film) filming(scene *Scene, n int) ([]Step, error) {
	shot := &scene.Shots[n]
	if kept := f.kept(shot.ID); kept != nil {
		if f.older(scene, n, kept) != "" {
			return nil, nil
		}
		return f.checking(shot, kept), nil
	}
	asked, waits := f.asked(scene, n)
	if waits != nil {
		return []Step{{Stage: Filming, Name: shot.ID, Waits: waits.Error()}}, nil
	}
	var steps []Step
	fitting, tried, faulty := f.fitting(shot.ID, asked), false, true
	seed := f.seed(shot.ID)
	for _, take := range fitting {
		missing := f.checking(shot, take)
		if f.Retakes > 0 && scene.continues(n+1) {
			for i := range missing {
				missing[i].among = Filming // a fault has this shot drawn again, and then all that go on from it
			}
		}
		steps = append(steps, missing...)
		tried = tried || take.Seed == seed
		faulty = faulty && len(missing) == 0 && take.faults() > 0
	}
	switch {
	case tried && (!faulty || len(fitting) > f.Retakes):
		return steps, nil
	case tried:
		seed++ // something was found in every take, and more are allowed
	}
	return append(steps, Step{Stage: Filming, Name: shot.ID, visual: f.asks[shot.ID].visual, key: fmt.Sprint(Filming, shot.ID, asked, seed), do: func(ctx context.Context, st *Studio, _ *Film, _ func(string)) (func(*Film) error, error) {
		request, err := f.shotRequest(scene, n)
		if err != nil {
			return nil, err
		}
		request.Seed = seed
		draw := st.film
		if shot.FromClip != nil {
			draw = st.drawTake
		}
		take, err := draw(ctx, request)
		if err != nil {
			return nil, err
		}
		take.Asked, take.Says = asked, shot.says()
		return func(now *Film) error {
			now.Takes[shot.ID] = append(now.Takes[shot.ID], take)
			now.Again[shot.ID] = max(now.Again[shot.ID], seed-int64(crc32.ChecksumIEEE([]byte(shot.ID))))
			return nil
		}, nil
	}}), nil
}

// film has a shot drawn.
func (st *Studio) film(ctx context.Context, request shotRequest) (Take, error) {
	request.Voices = slices.Clone(request.Voices)
	for i, voice := range request.Voices {
		sent, err := st.voice(ctx, voice.SHA256, "-ar", strconv.Itoa(limitsNow().ReferenceRate.count()))
		if err != nil {
			return Take{}, fmt.Errorf("the voice of %s: %w", voice.Label, err)
		}
		request.Voices[i].SHA256 = sent.DigestHex()
	}
	return st.drawTake(ctx, request)
}

func (st *Studio) drawTake(ctx context.Context, request shotRequest) (Take, error) {
	made, err := st.generate(ctx, "/v1/videos/generations", request)
	if err != nil {
		return Take{}, err
	}
	if request.Drift != nil {
		made.Drift = request.Drift // only the first shot of a take is measured
	}
	request.Model = cmp.Or(made.recipe, request.Model)
	frames, err := st.framesOf(ctx, made.id)
	return Take{Inputs: &request, Clip: made.id, Seed: request.Seed, Prompt: request.Prompt, Frames: frames, From: request.Overlap, Tail: made.Tail, Drift: made.Drift}, err
}

type takeBranch struct {
	Locked   []int   `json:"locked,omitzero" says:"One-based prompt lines to preserve at their current positions during this rewrite."`
	Refine   bool    `json:"refine,omitzero" says:"Finish this draft with its original seed and prepared inputs, leaving the draft available."`
	Revision int     `json:"revision"`
	Take     int     `json:"take" says:"Take number in the shot, starting at 1."`
	Prompt   *string `json:"prompt,omitzero" says:"Replace the prompt at the same seed. Omit to change only the seed."`
}

// A branch uses the prepared references of the reviewed take. It never
// replans the shot or changes what the film shows when the result arrives.
func (st *Studio) startBranch(ctx context.Context, ask askMake) error {
	f, err := st.Film(ctx, ask.Film)
	if err != nil {
		return err
	}
	b, takes := ask.Branch, f.Takes[ask.Shot]
	if b.Revision != f.Revision {
		return ErrChanged
	}
	if f.Production.Mode != movie || ask.Output != nil || ask.Preview != 0 || ask.Until != "" || b.Take < 1 || b.Take > len(takes) {
		return errors.New("choose a saved movie take to branch from")
	}
	if _, _, err := f.Script.Shot(ask.Shot); err != nil {
		return err
	}
	parent := takes[b.Take-1]
	if parent.Inputs == nil || parent.Inputs.Model == "" {
		return errors.New("this take has no saved generation inputs or recipe")
	}
	request, asked := *parent.Inputs, parent.Asked
	var invalidFinal error
	if b.Refine {
		if b.Prompt != nil || request.Engine != shotEngine || request.Preset != "draft" || request.Tail.Valid() || request.Overlap != 0 ||
			request.Frames != parent.Frames || request.FPS != limitsNow().FramesPerSecond.count() || !parent.within() {
			return errors.New("choose a complete H3 draft without changing its prompt or frame clock")
		}
		// The native recipe checks each latent stage against the resolved
		// model and its inputs. A saved final can skip the whole request.
		request.Preset, request.SaveTail = "final", true
		for _, done := range takes {
			if done.Parent == parent.Clip && done.Frames == request.Frames && reflect.DeepEqual(done.Inputs, &request) {
				if count, err := st.framesOf(ctx, done.Clip); err != nil {
					if ctx.Err() != nil {
						return err
					}
					invalidFinal = err
				} else if count == done.Frames {
					return nil
				}
			}
		}
	} else if b.Prompt != nil {
		if strings.TrimSpace(*b.Prompt) == "" || *b.Prompt == request.Prompt {
			return errors.New("enter a different prompt to keep the same seed")
		}
		old, next := strings.Split(request.Prompt, "\n"), strings.Split(*b.Prompt, "\n")
		for _, line := range b.Locked {
			if line < 1 || line > len(old) || line > len(next) || old[line-1] != next[line-1] {
				return fmt.Errorf("restore locked prompt line %d", line)
			}
		}
		request.Prompt = *b.Prompt
	}
	if b.Refine || b.Prompt != nil {
		request.Seed = 0
		asked, err = digest(request)
		if err != nil {
			return err
		}
		request.Seed = parent.Seed
	} else {
		for _, take := range takes {
			request.Seed = max(request.Seed, take.Seed)
		}
		request.Seed++
	}
	return st.start(ctx, ask, f.Revision, func(ctx context.Context, say func(string)) error {
		if invalidFinal != nil {
			say(fmt.Sprintf("Rebuilding an unreadable final take: %v", invalidFinal))
		}
		if err := st.prepareRender(ctx, request.work(request.Frames)); err != nil {
			return err
		}
		say(fmt.Sprintf("%s: %s from take %d", Filming, ask.Shot, b.Take))
		take, err := st.drawTake(ctx, request)
		if err != nil {
			return err
		}
		if b.Refine {
			if take.Frames != parent.Frames || take.Inputs.Model != request.Model {
				return errors.New("the finished take changed the recipe or frame count")
			}
			take.From, take.To = parent.From, parent.To
		}
		take.Asked, take.Parent, take.Says = asked, parent.Clip, parent.Says
		return st.record(ctx, ask.Film, func(now *Film) error {
			now.Takes[ask.Shot] = append(now.Takes[ask.Shot], take)
			return nil
		})
	})
}

// checking lists the checks of a take that were not made.
func (f *Film) checking(shot *Shot, take *Take) []Step {
	var steps []Step
	for _, name := range f.checks(shot, take) {
		if slices.Contains(take.Checked, name) {
			continue
		}
		clip, asked := take.Clip, take.Asked
		steps = append(steps, Step{Stage: Checking, Name: shot.ID + ": " + checks[name], key: fmt.Sprint(Checking, name, shot.ID, clip, asked), do: func(ctx context.Context, st *Studio, film *Film, _ func(string)) (func(*Film) error, error) {
			scene, n, err := film.Script.Shot(shot.ID)
			if err != nil {
				return nil, err
			}
			found, measured, err := st.inspectTake(ctx, name, film, scene, n, clip)
			if err != nil {
				return nil, err
			}
			return func(now *Film) error {
				take := find(now.Takes[shot.ID], func(t *Take) bool { return t.Clip == clip && t.Asked == asked })
				if take == nil {
					return ErrChanged
				}
				for _, check := range measured {
					if !slices.Contains(take.Checked, check) {
						take.Checked = append(take.Checked, check)
					}
				}
				take.Found = append(take.Found, found...)
				return nil
			}, nil
		}})
	}
	return steps
}

// Run makes what a film needs up to a stage, all of it without one: of the whole film, or of one shot. What cannot be made
// is left and the rest goes on; the error is all that is missing at the end. Everything is recorded in the film as soon as
// it is made, and with what it was made from: a change of the script during a run is never lost, and only has its shot made
// again.
func (st *Studio) Run(ctx context.Context, id, shot, until string, say func(string)) error {
	last, err := stage(until)
	if err != nil {
		return err
	}
	// A film run is a single writing operation. If reasoning ran out
	// of room on the outline, do not pay for another cutoff on every
	// shot. A change of writer or a new run starts independently.
	var model string
	var ask Ask
	writer := func(st *Studio, id string) Ask {
		if ask == nil || id != model {
			model, ask = id, st.Chat(id)
		}
		return ask
	}
	tried := map[string]error{}
	for {
		film, err := st.Film(ctx, id)
		if err != nil {
			return err
		}
		steps, err := film.steps(shot, writer)
		if err != nil {
			return err
		}
		steps = slices.DeleteFunc(steps, func(s Step) bool { return slices.Index(stages, s.Stage) > last })
		next := find(steps, func(s *Step) bool {
			_, was := tried[s.key]
			return s.Waits == "" && !was
		})
		if next == nil {
			var missing []error
			for _, step := range steps {
				reason := errors.New(step.Waits)
				if step.Waits == "" {
					reason = tried[step.key]
				}
				missing = append(missing, fmt.Errorf("%s: %s: %w", step.Stage, step.Name, reason))
			}
			return errors.Join(missing...)
		}
		if err := st.prepareRender(ctx, next.renderWork()); err != nil {
			return err
		}
		say(next.Stage + ": " + next.Name)
		record, err := next.do(ctx, st, film, say)
		if err == nil {
			err = st.record(ctx, id, record)
		}
		if ctx.Err() != nil {
			return errors.Join(ctx.Err(), err)
		}
		if err == nil {
			err = errors.New("it was made and then taken back")
		} else {
			say(fmt.Sprintf("%s: %s failed: %v", next.Stage, next.Name, err))
		}
		tried[next.key] = err
	}
}
