package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"log"
	"runtime/debug"
	"slices"
)

// run is the making of a film in the background.
type run struct {
	stop  context.CancelFunc
	said  []string
	ended bool
	left  error         // what was not made, and why
	news  chan struct{} // closed when there is more to tell
}

// Progress is how far the newest run of a film has come.
type Progress struct {
	Running bool     `json:"running"`
	Lines   int      `json:"lines"`         // how many lines it said so far
	Said    []string `json:"said,omitzero"` // those that were asked for: what was made, one after the other
	Left    string   `json:"left,omitzero"` // what was not made and why, a line for each, once it ended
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

// Start makes a film in the background, as Run does. A film has one run at a time.
func (st *Studio) Start(ctx context.Context, id, shot, until string) error {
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
	return st.start(ctx, id, func(ctx context.Context, say func(string)) error {
		return st.Run(ctx, id, shot, until, say)
	})
}

func (st *Studio) start(ctx context.Context, id string, work func(context.Context, func(string)) error) error {
	st.running.Lock()
	defer st.running.Unlock()
	if st.closed {
		return errors.New("the server is stopping")
	}
	if last := st.runs[id]; last != nil && !last.ended {
		return errors.New("it is being made already")
	}
	ctx, stop := context.WithCancel(context.WithoutCancel(ctx))
	r := &run{stop: stop, news: make(chan struct{})}
	if st.runs == nil {
		st.runs = map[string]*run{}
	}
	st.runs[id] = r
	st.making.Go(func() {
		defer stop()
		st.changed()
		err := unbroken(id, func() error {
			return work(ctx, func(line string) {
				st.tell(r, func() { r.said = append(r.said, line) })
			})
		})
		if ctx.Err() != nil {
			err = errors.New("it was stopped")
		}
		st.tell(r, func() { r.ended, r.left = true, err })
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
	now := Progress{Running: !r.ended, Lines: len(r.said), Said: slices.Clone(r.said[min(max(after, 0), len(r.said)):])}
	if r.left != nil {
		now.Left = r.left.Error()
	}
	return now, r.news
}

// Stop ends a film's run. What it made stays.
func (st *Studio) Stop(id string) {
	st.running.Lock()
	defer st.running.Unlock()
	if r := st.runs[id]; r != nil {
		r.stop()
	}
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
