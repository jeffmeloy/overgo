package bookstudio

import (
	"cmp"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"log"
	"runtime/debug"
	"slices"
	"time"

	"overgo/internal/artifact"
)

// run is the making of a film in the background.
type run struct {
	Progress
	started time.Time
	stop    context.CancelFunc
	news    chan struct{} // closed when there is more to tell
}

// Progress is how far the newest run of a film has come.
type Progress struct {
	Job       string      `json:"job,omitzero"`
	Revision  int         `json:"revision,omitzero"`
	Scope     string      `json:"scope,omitzero"`
	Output    bool        `json:"output,omitzero"`
	Operation artifact.ID `json:"operation,omitzero"`
	ElapsedMS int64       `json:"elapsed_ms,omitzero"`
	Running   bool        `json:"running"`
	Lines     int         `json:"lines"`         // how many lines it said so far
	Said      []string    `json:"said,omitzero"` // those that were asked for: what was made, one after the other
	Left      string      `json:"left,omitzero"` // what was not made and why, a line for each, once it ended
	work      RenderWork
}

// A render can submit several independent operations. Only an operation started
// through this run's context can appear as its current job.
type renderContext struct{}

type rendering struct {
	st *Studio
	r  *run
}

// ReportOperation attaches a native generation to the render that submitted it.
func ReportOperation(ctx context.Context, id artifact.ID) {
	if job, ok := ctx.Value(renderContext{}).(rendering); ok {
		job.st.tell(job.r, func() { job.r.Operation = id })
	}
}

// Check each step as it starts. A long render can outlive the available
// memory or storage that the editor showed when it started.
func (st *Studio) prepareRender(ctx context.Context, work RenderWork) error {
	if job, ok := ctx.Value(renderContext{}).(rendering); ok {
		st.running.Lock()
		job.r.work = work
		job.r.Operation = artifact.ID{}
		st.running.Unlock()
	}
	if st.Resources != nil {
		if warning := st.Resources(ctx, work).Warning; warning != "" {
			return errors.New(warning)
		}
	}
	return nil
}

// tell adds a line to what a run said, or its end, and wakes whoever waits for that.
func (st *Studio) tell(r *run, add func()) {
	st.running.Lock()
	add()
	close(r.news)
	r.news = make(chan struct{})
	st.running.Unlock()
	st.changed()
}

// A film has one background run at a time.
func (st *Studio) startFilm(ctx context.Context, ask askMake) error {
	id, shot, until := ask.Film, ask.Shot, ask.Until
	film, err := st.Film(ctx, id)
	if err != nil {
		return err
	}
	if film.Production.Mode != followAudio || shot != "" {
		if err := film.movieReady(); err != nil {
			return err
		}
	}
	if shot != "" {
		if _, _, err := film.Script.Shot(shot); err != nil {
			return err
		}
	}
	if _, err := stage(until); err != nil {
		return err
	}
	return st.start(ctx, ask, film.Revision, func(ctx context.Context, say func(string)) error {
		return st.Run(ctx, id, shot, until, say)
	})
}

func (st *Studio) start(ctx context.Context, ask askMake, revision int, work func(context.Context, func(string)) error) error {
	if ask.Revision != 0 && ask.Revision != revision {
		return ErrChanged
	}
	id, scope := ask.Film, "Whole film"
	switch {
	case ask.Extend != nil:
		scope = "Continue · " + cmp.Or(ask.Shot, "imported footage")
	case ask.Output != nil:
		scope = fmt.Sprintf("%s · %s · %dp", ask.Output.Scope, ask.Output.Quality, ask.Output.Height)
	case ask.Preview != 0:
		scope = "Preview · " + cmp.Or(ask.Shot, ask.Until)
	case ask.Shot != "":
		scope = "Shot " + ask.Shot
	}
	if ask.Until != "" && ask.Preview == 0 {
		scope += " through " + ask.Until
	}
	st.running.Lock()
	defer st.running.Unlock()
	if st.closed {
		return errors.New("the server is stopping")
	}
	if last := st.runs[id]; last != nil && last.Running {
		return errors.New("it is being made already")
	}
	ctx, stop := context.WithCancel(context.WithoutCancel(ctx))
	r := &run{stop: stop, news: make(chan struct{}), started: time.Now(),
		Progress: Progress{Running: true, Job: rand.Text(), Revision: revision, Scope: scope, Output: ask.Output != nil}}
	ctx = context.WithValue(ctx, renderContext{}, rendering{st, r})
	if st.runs == nil {
		st.runs = map[string]*run{}
	}
	st.runs[id] = r
	st.making.Go(func() {
		defer stop()
		st.changed()
		err := unbroken(id, func() error {
			return work(ctx, func(line string) {
				st.tell(r, func() { r.Said = append(r.Said, line) })
			})
		})
		if ctx.Err() != nil {
			err = errors.New("it was stopped")
		}
		st.tell(r, func() {
			r.Running = false
			if err != nil {
				r.Left = err.Error()
			}
			r.ElapsedMS = time.Since(r.started).Milliseconds()
		})
	})
	return nil
}

// unbroken gives a panic as an error. A run in the background has nothing above it: what panicked in one ended the server,
// with every request it held. The run ends instead, after the line that says what it was making, and what it made stays.
func unbroken(id string, run func() error) (err error) {
	defer func() {
		if broke := recover(); broke != nil {
			log.Printf("bookstudio: the making of %s broke: %v\n%s", id, broke, debug.Stack())
			err = fmt.Errorf("it broke, which is a fault of BookStudio: %v", broke)
		}
	}()
	return run()
}

// Progress waits until a film's newest run said more than some lines, or has ended, or the question is given up.
func (st *Studio) Progress(ctx context.Context, id string, after int) (Progress, error) {
	if _, err := st.Film(ctx, id); err != nil {
		return Progress{}, err
	}
	for {
		now, news := st.progress(id, after)
		if !now.Running || len(now.Said) > 0 {
			return now, nil
		}
		select {
		case <-news:
		case <-ctx.Done():
			return now, nil
		}
	}
}

func (st *Studio) progress(id string, after int) (Progress, <-chan struct{}) {
	st.running.Lock()
	defer st.running.Unlock()
	r := st.runs[id]
	if r == nil {
		return Progress{}, nil
	}
	now := r.Progress
	now.Lines = len(r.Said)
	now.Said = slices.Clone(r.Said[min(max(after, 0), now.Lines):])
	if now.Running {
		now.ElapsedMS = time.Since(r.started).Milliseconds()
	}
	return now, r.news
}

// Stop ends only the run that the caller saw. What it made stays.
func (st *Studio) Stop(id, job string) error {
	st.running.Lock()
	defer st.running.Unlock()
	r := st.runs[id]
	if r == nil || r.Job != job {
		return ErrChanged
	}
	r.stop()
	return nil
}

// Close ends every run and waits for them.
func (st *Studio) Close() {
	st.running.Lock()
	st.closed = true
	for _, r := range st.runs {
		r.stop()
	}
	st.running.Unlock()
	st.making.Wait()
}

// changed tells whoever shows films that one of them changed.
func (st *Studio) changed() {
	if st.Changed != nil {
		st.Changed()
	}
}

// RenderWork names one runnable step. Work downstream of missing pictures,
// recordings or script edits cannot be priced yet.
type RenderWork struct {
	Name, Recipe          string
	Width, Height, Frames int
}

func (step *Step) renderWork() RenderWork {
	work := step.visual
	work.Name = step.Stage + " · " + step.Name
	return work
}

func (p pictureRequest) work() RenderWork {
	return RenderWork{Recipe: p.Model, Width: p.Width, Height: p.Height}
}

func (s shotRequest) work(frames int) RenderWork {
	return RenderWork{Recipe: s.Model, Width: s.RefineWidth, Height: s.RefineHeight, Frames: frames}
}

// A nil reading is unknown. Zero free bytes is a reading.
type RenderResources struct {
	Unavailable string  `json:"unavailable,omitzero"`
	Step        string  `json:"step,omitzero"`
	Busy        bool    `json:"busy,omitzero"`
	FreeDevice  *uint64 `json:"free_device,omitempty"`
	FreeStorage *uint64 `json:"free_storage,omitempty"`
	Peak        uint64  `json:"peak,omitzero"`
	Output      uint64  `json:"output,omitzero"`
	ColdNS      uint64  `json:"cold_ns,omitzero"`
	WarmNS      uint64  `json:"warm_ns,omitzero"`
	WithoutLoad bool    `json:"without_load,omitzero"`
	Warning     string  `json:"warning,omitzero"`
}
