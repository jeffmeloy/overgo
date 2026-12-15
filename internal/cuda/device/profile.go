package device

import (
	"errors"
	"time"

	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
)

// LaunchProfile times each kernel a State launches on its stream between two timing events and files it under the
// operation its launcher names (Operation) and the phase of it the launcher is in (Phase): what one launch took on the
// device, apart from the launches queued around it. Resolve reads the times once the stream has passed them and hands
// them to the requesting workflow section.
type LaunchProfile struct {
	Record    processmeasure.LaunchRecorder
	part      string
	attention *processmeasure.AttentionShape
	phase     string
	// library names the library calls queued since the last launch (Library).
	library        string
	pending        []timedLaunch
	lastSubmission time.Time
	hostGap        time.Duration
}

// timedLaunch is one launch between its two timing events, not yet read.
type timedLaunch struct {
	part        string
	attention   *processmeasure.AttentionShape
	phase       string
	kernel      string
	start, done driver.Event
	// after names the library calls queued between the launch before it and this one, none where there were none.
	after   string
	hostGap time.Duration
}

// Operation begins the launches of one operation: part names it, attention is its shape where it is an attention, and
// its launches are in the kernel phase until Phase says otherwise.
func (p *LaunchProfile) Operation(part string, attention *processmeasure.AttentionShape) {
	if p == nil {
		return
	}
	p.part, p.attention, p.phase = part, attention, processmeasure.LaunchPhaseKernel
}

// Phase files the operation's launches from here on under phase (processmeasure.LaunchPhasePreparation or
// processmeasure.LaunchPhaseKernel).
func (p *LaunchProfile) Phase(phase string) {
	if p == nil {
		return
	}
	p.phase = phase
}

// Start marks state's stream before a launch with a timing event, which Finish takes once the launch is queued.
func (p *LaunchProfile) Start(state *State) (driver.Event, error) {
	if len(p.pending) > 0 {
		p.hostGap = time.Since(p.lastSubmission)
	}
	return state.Driver.TimingEvent(state.Stream)
}

// Finish marks state's stream after a launch of kernel begun at start, launched or refused with launched, and keeps
// the two events until Resolve reads them; a refused launch keeps none.
func (p *LaunchProfile) Finish(state *State, kernel string, start driver.Event, launched error) error {
	if launched != nil {
		return errors.Join(launched, state.Driver.ReleaseEvent(start))
	}
	done, err := state.Driver.TimingEvent(state.Stream)
	if err != nil {
		return errors.Join(err, state.Driver.ReleaseEvent(start))
	}
	p.pending = append(p.pending, timedLaunch{part: p.part, attention: p.attention, phase: p.phase, kernel: kernel, start: start, done: done, after: p.library, hostGap: p.hostGap})
	p.lastSubmission = time.Now()
	p.library = ""
	return nil
}

// Library notes a library call (cuBLAS, cuDNN) queued on the stream before the next launch, so the device time
// between launches is attributed to an interval containing library work.
func (p *LaunchProfile) Library(call string) {
	if p == nil {
		return
	}
	if p.library != "" {
		p.library += "+"
	}
	p.library += call
}

// Resolve waits for state's stream, adds each pending launch's time to the section's launches and releases its events.
func (p *LaunchProfile) Resolve(state *State) error {
	if p == nil || len(p.pending) == 0 {
		return nil
	}
	err := state.Driver.StreamSynchronize(state.Stream)
	for index, launch := range p.pending {
		if err == nil {
			var milliseconds float32
			milliseconds, err = state.Driver.EventMilliseconds(launch.start, launch.done)
			if err == nil {
				p.Record.Add(launch.part, launch.attention, launch.phase, launch.kernel, float64(milliseconds))
			}
		}
		// Submission latency can overlap device work. A stream interval alone
		// cannot establish whether the device was waiting for the host.
		if err == nil && index > 0 {
			p.Record.Add(launch.part, launch.attention, processmeasure.LaunchPhaseHostGap, launch.kernel, float64(launch.hostGap)/float64(time.Millisecond))
			var between float32
			between, err = state.Driver.EventMilliseconds(p.pending[index-1].done, launch.start)
			switch {
			case err != nil:
			case launch.after != "":
				p.Record.Add(launch.part, launch.attention, processmeasure.LaunchPhaseLibrary, launch.after, float64(between))
			default:
				p.Record.Add(launch.part, launch.attention, processmeasure.LaunchPhaseStreamGap, launch.kernel, float64(between))
			}
		}
	}
	for _, launch := range p.pending {
		err = errors.Join(err, state.Driver.ReleaseEvent(launch.start), state.Driver.ReleaseEvent(launch.done))
	}
	p.pending, p.library = p.pending[:0], ""
	return err
}
