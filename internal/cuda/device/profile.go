package device

import (
	"errors"
	"time"

	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
)

// LaunchTiming keeps optional measurement storage out of the worker's state.
type LaunchTiming interface {
	Operation(string, *processmeasure.AttentionShape)
	Phase(string)
	SetWork(processmeasure.LaunchWork)
	Start(*State) (driver.Event, error)
	Finish(*State, string, driver.Event, error) error
	TimeLibrary(*State, string, func() error) error
	Resolve(*State) error
}

func NewLaunchProfile(record processmeasure.LaunchRecorder, floor processmeasure.FloorReader) LaunchTiming {
	return &LaunchProfile{record: record, readFloor: floor}
}

func (s *State) ProfilePhase(phase string) {
	if s.Profile != nil {
		s.Profile.Phase(phase)
	}
}

// LaunchProfile times each kernel or library call on the stream between two timing events and files it under the
// operation its launcher names (Operation) and the phase of it the launcher is in (Phase): what one launch took on the
// device, apart from the launches queued around it. Resolve reads the times once the stream has passed them and hands
// them to the requesting workflow section.
type LaunchProfile struct {
	record         processmeasure.LaunchRecorder
	readFloor      processmeasure.FloorReader
	work           processmeasure.LaunchWork
	part           string
	attention      *processmeasure.AttentionShape
	phase          string
	pending        []timedLaunch
	lastSubmission time.Time
	hostGap        time.Duration
}

// timedLaunch is one launch between its two timing events, not yet read.
type timedLaunch struct {
	processmeasure.Launch
	start, done driver.Event
	hostGap     time.Duration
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

// SetWork describes only the next submission. finish consumes it so a
// subsequent pack or fused kernel cannot inherit a product's shape.
func (p *LaunchProfile) SetWork(work processmeasure.LaunchWork) {
	p.work = work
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
	return p.finish(state, p.phase, kernel, start, launched)
}

// TimeLibrary brackets one library submission on the same stream as the
// surrounding kernels, including when there are no surrounding kernels.
func (p *LaunchProfile) TimeLibrary(state *State, name string, submit func() error) error {
	start, err := p.Start(state)
	if err != nil {
		return err
	}
	return p.finish(state, processmeasure.LaunchPhaseLibrary, name, start, submit())
}

func (p *LaunchProfile) finish(state *State, phase, kernel string, start driver.Event, launched error) error {
	work := p.work
	p.work = processmeasure.LaunchWork{}
	if launched != nil {
		return errors.Join(launched, state.Driver.ReleaseEvent(start))
	}
	done, err := state.Driver.TimingEvent(state.Stream)
	if err != nil {
		return errors.Join(err, state.Driver.ReleaseEvent(start))
	}
	p.pending = append(p.pending, timedLaunch{
		Launch: processmeasure.Launch{Part: p.part, Attention: p.attention, Phase: phase, Kernel: kernel, Launches: 1, Work: work},
		start:  start, done: done, hostGap: p.hostGap,
	})
	p.lastSubmission = time.Now()
	return nil
}

// Resolve waits for state's stream, adds each pending launch's time to the section's launches and releases its events.
func (p *LaunchProfile) Resolve(state *State) error {
	if p == nil || len(p.pending) == 0 {
		return nil
	}
	uuid, err := state.Driver.DeviceUUID(state.Device)
	err = errors.Join(err, state.Driver.StreamSynchronize(state.Stream))
	for index, launch := range p.pending {
		if err == nil {
			var milliseconds float32
			milliseconds, err = state.Driver.EventMilliseconds(launch.start, launch.done)
			if err == nil {
				launch.Device, launch.Milliseconds = uuid, float64(milliseconds)
				p.record.Add(launch.Launch, p.readFloor)
			}
		}
		// Submission latency can overlap device work. A stream interval alone
		// cannot establish whether the device was waiting for the host.
		if err == nil && index > 0 {
			launch.Phase, launch.Milliseconds = processmeasure.LaunchPhaseHostGap, float64(launch.hostGap)/float64(time.Millisecond)
			p.record.Add(launch.Launch, nil)
			var between float32
			between, err = state.Driver.EventMilliseconds(p.pending[index-1].done, launch.start)
			if err == nil {
				launch.Phase, launch.Milliseconds = processmeasure.LaunchPhaseStreamGap, float64(between)
				p.record.Add(launch.Launch, nil)
			}
		}
	}
	for _, launch := range p.pending {
		err = errors.Join(err, state.Driver.ReleaseEvent(launch.start), state.Driver.ReleaseEvent(launch.done))
	}
	p.pending = p.pending[:0]
	return err
}
