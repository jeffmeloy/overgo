package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"image"
	"net/url"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

type chainLimits struct {
	Clips   int     `json:"clips" says:"Maximum number of new clips. Zero requires a duration limit."`
	Seconds float64 `json:"seconds,omitzero" says:"Maximum new footage in seconds, excluding repeated frames."`
	Retries int     `json:"retries" says:"Additional generation attempts allowed per clip."`
	Stop    string  `json:"stop" says:"Review each clip (review), pause on frame warnings (warnings), or stop only on faults and limits (faults)."`
}

// The cursor and the take it names are saved in one film revision. An edit,
// undo or replacement of that revision invalidates the remaining work.
type clipChain struct {
	Limits   chainLimits `json:"limits"`
	Revision int         `json:"revision"`
	Shot     string      `json:"shot"`
	Take     int         `json:"take"`
	Prompt   string      `json:"prompt"`
	Frames   int         `json:"frames"`
	Done     int         `json:"done"`
	Attempts int         `json:"attempts"`
	Review   bool        `json:"review,omitzero"`
	End      string      `json:"end,omitzero"`
}

func (c *clipChain) limit() string {
	if c.Limits.Clips > 0 && c.Done >= c.Limits.Clips {
		return "Clip limit reached"
	}
	l := limitsNow()
	if c.Limits.Seconds > 0 && (float64(c.Done)+1)*float64(c.Frames-l.HeldFrames.count()) > c.Limits.Seconds*l.FramesPerSecond.Value {
		return "Duration limit reached"
	}
	if c.Attempts > c.Limits.Retries {
		return "Retry limit reached"
	}
	return ""
}

func (st *Studio) startChain(ctx context.Context, f *Film, ask askMake) error {
	e := ask.Extend
	if f.Revision != e.Revision {
		return ErrChanged
	}
	if e.Draft {
		return errors.New("draft cannot save motion state for a chain")
	}
	c := f.Chain
	approve := e.Method == "approve"
	if l := e.Chain; l != nil {
		if e.Method != "native" || l.Clips < 0 || l.Seconds < 0 || l.Clips == 0 && l.Seconds == 0 ||
			l.Retries < 0 || l.Stop != "review" && l.Stop != "warnings" && l.Stop != "faults" {
			return errors.New("choose native continuation, a positive clip or duration limit, retries and a stop condition")
		}
		c = &clipChain{Revision: f.Revision, Shot: ask.Shot, Take: e.Take, Prompt: e.Prompt, Frames: e.Frames, Limits: *l}
	} else {
		if c == nil || c.Revision != f.Revision || c.Shot != ask.Shot || c.Take != e.Take {
			return ErrChanged
		}
		if c.End != "" || c.Review != approve || e.Prompt != "" || e.Frames != 0 {
			return errors.New("resume only the saved range and approve the pending take before continuing")
		}
	}
	if why := c.limit(); why != "" {
		return errors.New(why)
	}
	p, err := st.nextClip(ctx, f, c, ask)
	if err != nil {
		return err
	}
	return st.start(ctx, ask, f.Revision, func(ctx context.Context, say func(string)) error {
		left, err := st.chainFrames(ctx, &f.Takes[c.Shot][c.Take-1])
		if err != nil {
			return err
		}
		// Stop takes effect between attempts, after saving an in-flight clip.
		work := context.WithoutCancel(ctx)
		human := approve || e.Chain != nil
		for {
			if err := ctx.Err(); err != nil {
				return err
			}
			// Reserve each attempt before dispatch so restarting cannot grant another retry.
			_, err := c.save(work, st, f.ID, human, func(now *Film) {
				if approve {
					now.Keep[c.Shot] = p.source.String()
				}
				c.Review = false
				c.Attempts++
			})
			if err != nil {
				return err
			}
			approve, human = false, false
			say(fmt.Sprintf("Clip %d · %s · attempt %d", c.Done+1, p.shot, c.Attempts))
			take, drawErr := p.draw(work, st)
			if drawErr != nil {
				_, transient := errors.AsType[transientFailure](drawErr)
				_, transport := errors.AsType[*url.Error](drawErr)
				if (transient || transport) && c.Attempts <= c.Limits.Retries {
					say(drawErr.Error())
					continue
				}
			} else {
				left, drawErr = st.checkJoin(work, f, left, &take)
			}
			f, err = c.save(work, st, f.ID, false, func(now *Film) {
				if drawErr != nil {
					c.End = drawErr.Error()
					return
				}
				now.Script = f.Script
				now.Takes[p.shot] = []Take{take}
				c.Shot, c.Take, c.Attempts = p.shot, 1, 0
				c.Done++
				c.End = c.limit()
				c.Review = c.End == "" && (c.Limits.Stop == "review" || c.Limits.Stop == "warnings" && len(take.Found) > 0)
			})
			if err != nil || drawErr != nil || c.End != "" || c.Review || ctx.Err() != nil {
				return errors.Join(err, drawErr)
			}
			p, err = st.nextClip(ctx, f, c, ask)
			if err != nil {
				return err
			}
		}
	})
}

func (c *clipChain) save(ctx context.Context, st *Studio, id string, human bool, change func(*Film)) (*Film, error) {
	apply := func(now *Film) error {
		if now.Revision != c.Revision {
			return ErrChanged
		}
		change(now)
		c.Revision++
		now.Chain = c
		return nil
	}
	if human {
		return st.Change(ctx, id, apply)
	}
	return st.change(ctx, id, apply, (*Film).follows)
}

func (st *Studio) nextClip(ctx context.Context, f *Film, c *clipChain, ask askMake) (*plannedExtension, error) {
	ask.Shot = c.Shot
	ask.Extend = &extension{Revision: c.Revision, Take: c.Take, Method: "native", Prompt: c.Prompt, Frames: c.Frames}
	p, err := st.planExtension(ctx, f, ask)
	if err != nil {
		return nil, err
	}
	if p.alternate {
		return nil, errors.New("start a chain at the last take of an ending")
	}
	sc, n, err := f.Script.Shot(c.Shot)
	if err != nil {
		return nil, err
	}
	source := f.Takes[c.Shot][c.Take-1]
	if sc.continues(n) {
		before, err := f.shows(sc, n-1)
		if err != nil {
			return nil, fmt.Errorf("failed join: predecessor: %w", err)
		}
		if source.Inputs.Tail != before.Tail || source.Inputs.Overlap != source.From || f.restartReason(before) != "" {
			return nil, errors.New("failed join: stale predecessor")
		}
	}
	inputs := []artifact.ID{p.source}
	if p.request.Portrait.Valid() {
		inputs = append(inputs, p.request.Portrait)
	}
	for _, refs := range [][]reference{p.request.Pictures, p.request.Voices} {
		for _, ref := range refs {
			id, err := artifact.ParseID("file:sha256:" + ref.SHA256)
			if err != nil {
				return nil, err
			}
			inputs = append(inputs, id)
		}
	}
	for _, id := range inputs {
		if ok, err := st.Store.HasContent(ctx, id); err != nil || !ok {
			return nil, errors.Join(err, fmt.Errorf("missing chain input %s", id))
		}
	}
	return p, nil
}

// Retain only the neighbourhood of the last usable frame for the next join.
func (st *Studio) chainFrames(ctx context.Context, t *Take) ([]image.Image, error) {
	data, _, err := st.file(ctx, t.Clip)
	if err != nil {
		return nil, err
	}
	l := limitsNow()
	shape, err := media.MP4FrameGrid(data)
	if err != nil || shape.Frames != t.Frames || shape.FPS != l.FramesPerSecond.count() {
		return nil, errors.Join(err, errors.New("failed join: incompatible frame clock"))
	}
	frames, err := media.DecodeEncodedVideoCovering(ctx, data, "", l.FramesPerSecond.Value, t.Frames, l.WatchedWidth.count(), l.WatchedHeight.count())
	if err != nil || len(frames) != t.Frames || t.From < 0 || t.From >= len(frames) {
		return nil, errors.Join(err, errors.New("failed join: incomplete frames"))
	}
	return frames[t.From:], nil
}

// Test the actual seam after discarding the repeated opening. Use the same
// local movement and brightness thresholds as the take's frame check.
func (st *Studio) checkJoin(ctx context.Context, f *Film, left []image.Image, take *Take) ([]image.Image, error) {
	if why := st.restartReason(ctx, f, take); why != "" {
		return nil, errors.New("failed join: " + why)
	}
	right, err := st.chainFrames(ctx, take)
	if err != nil {
		return nil, err
	}
	edge := limitsNow().JumpAround.count() + 1
	last := left[max(0, len(left)-edge):]
	first := right[:min(len(right), edge)]
	if changeAt(shifts(slices.Concat(last, first)), len(last)).jump() {
		return nil, errors.New("failed join: picture or brightness jumps at the first new frame")
	}
	take.Checked = []string{"frames"}
	take.Found = watch(right)
	return slices.Clone(right[len(right)-len(first):]), nil
}
