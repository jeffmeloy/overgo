package capabilityruntime

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
)

// idleReleaser is a session director that can give back the memory its idle sessions hold.
type idleReleaser interface {
	idleFor(string, []idleCandidate) []idleCandidate
	releaseIdle(context.Context) (int, error)
}

// idleSessions are the session directors of this process, made and not yet closed: a media model's sessions stay
// resident for the life of its director, which is the process's, so another model the process opens finds the card
// held by them unless they give it back.
var idleSessions = struct {
	sync.Mutex
	directors map[idleReleaser]struct{}
}{directors: map[idleReleaser]struct{}{}}

// holdsSessions records director among the process's session directors, and forgets records it again.
func holdsSessions(director idleReleaser, holds bool) {
	idleSessions.Lock()
	defer idleSessions.Unlock()
	if holds {
		idleSessions.directors[director] = struct{}{}
		return
	}
	delete(idleSessions.directors, director)
}

// idleHolder is a part a model keeps on the card beside its sessions, given back as they are (ReleasesIdle).
type idleHolder struct {
	release func(context.Context) (int, error)
}

// releaseIdle gives the part back.
func (holder *idleHolder) releaseIdle(ctx context.Context) (int, error) {
	return holder.release(ctx)
}

// ReleasesIdle registers an auxiliary allocation on CUDA device zero for the life of the process: a part a model keeps
// on the card beside its sessions and between its requests, as Wan's text encoder, read by every Wan session, kept its
// context and the card's turn when they closed (card-turn/honest-handover).
func ReleasesIdle(release func(context.Context) (int, error)) {
	holdsSessions(&idleHolder{release: release}, true)
}

// ReleaseIdleSessions closes every session no lease holds, of every session director of this process, as the
// director's own eviction closes one, and every part a model keeps beside them (ReleasesIdle), and says how many it
// closed. A model about to open calls it so it is not refused
// room the idle sessions hold (judge-speed/media-residency: beside two clips the Wan student had drawn, a judge's
// projector found 10 MB of the card free for a 72 MB encode); each session loads again on its next request, and a
// session in use is left as it is.
func ReleaseIdleSessions(ctx context.Context) (int, error) {
	return LoadFit{}.MakeRoom(ctx)
}

// sessionUse orders successful leases across model families.
var sessionUse atomic.Uint64

// LoadFit limits a measured admission to its incoming session and the
// one idle recipe it was measured beside. The director checks these keys
// after the store lookup, only when it actually needs to load.
type LoadFit struct {
	Device, Policy string
	Recipe         artifact.ID
	Beside         artifact.ID
	Need, Total    uint64
	Read           func(context.Context) (devicestats.DeviceMemory, error)
}

type loadFitKey struct{}

// WithLoadFit passes the server's qualification to the load on a cache miss.
func WithLoadFit(ctx context.Context, fit LoadFit) context.Context {
	return context.WithValue(ctx, loadFitKey{}, fit)
}

func prepareLoad(ctx context.Context, key sessionKey) error {
	fit, ok := ctx.Value(loadFitKey{}).(LoadFit)
	if ok && fit.Need > 0 && fit.Total > 0 && fit.Read != nil && fit.Beside.Valid() &&
		fit.Device == key.device && fit.Recipe.Valid() && fit.Recipe == key.recipe && fit.Policy == key.policy {
		_, err := fit.MakeRoom(ctx)
		return err
	}
	_, err := ReleaseIdleSessions(ctx)
	return err
}

type idleCandidate struct {
	recipe artifact.ID
	used   uint64
	evict  func(context.Context) (int, error)
}

// ReleasesIdle owns the auxiliary allocations on CUDA device zero, the
// device opened by Wan's prompt encoder and Realita's renderer. A hook
// stays registered when empty. Its release count tells us whether there
// was a resident. Zero use sorts hooks before every numbered lease.
func (holder *idleHolder) idleFor(device string, candidates []idleCandidate) []idleCandidate {
	if device != "cuda:0" {
		return candidates
	}
	return append(candidates, idleCandidate{evict: holder.release})
}

// MakeRoom takes the complete admission budget (peak, margin and reserve).
// Unmeasured loads and explicit handovers release all idle state. Measured
// callers must supply the device reading again after each retirement.
func (fit LoadFit) MakeRoom(ctx context.Context) (int, error) {
	device, need, read := fit.Device, fit.Need, fit.Read
	idleSessions.Lock()
	directors := make([]idleReleaser, 0, len(idleSessions.directors))
	for director := range idleSessions.directors {
		directors = append(directors, director)
	}
	idleSessions.Unlock()
	released := 0
	if need == 0 {
		var result error
		for _, director := range directors {
			closed, err := director.releaseIdle(ctx)
			released += closed
			result = errors.Join(result, err)
		}
		return released, result
	}
	if read == nil || device == "" {
		return 0, errors.New("capability runtime: missing device memory reader")
	}
	var candidates []idleCandidate
	for _, director := range directors {
		candidates = director.idleFor(device, candidates)
	}
	slices.SortFunc(candidates, func(a, b idleCandidate) int { return cmp.Compare(a.used, b.used) })
	paired := fit.Beside.Valid()
	for {
		if err := ctx.Err(); err != nil {
			return released, err
		}
		memory, err := read(ctx)
		if cause := ctx.Err(); cause != nil {
			return released, cause
		}
		if err == nil && (need > memory.TotalBytes || memory.FreeBytes > memory.TotalBytes) {
			return released, errors.New("capability runtime: insufficient measured device memory")
		}
		// A measured pair must rule out even an idle part that fits.
		// A registered hook precedes all numbered leases. Empty hooks
		// keep the pair eligible. An actual release disqualifies it.
		probe := paired && len(candidates) > 0 && candidates[0].used == 0
		match := len(candidates) == 1 && candidates[0].recipe == fit.Beside
		if paired && (err != nil || memory.TotalBytes != fit.Total || released != 0 || !probe && !match) {
			// Recheck only captured leases on this device. A session
			// borrowed or replaced during the read is no longer idle.
			var result error
			for _, candidate := range candidates {
				if cause := ctx.Err(); cause != nil {
					return released, errors.Join(result, cause)
				}
				n, closeErr := candidate.evict(ctx)
				released += n
				result = errors.Join(result, closeErr)
			}
			return released, result
		}
		if err != nil {
			return released, err
		}
		if fits, _ := memory.Fits(need); fits && !probe {
			return released, nil
		}
		if len(candidates) == 0 {
			return released, errors.New("capability runtime: insufficient measured device memory")
		}
		n, err := candidates[0].evict(ctx)
		released += n
		if err != nil {
			return released, err
		}
		candidates = candidates[1:]
	}
}

// releaseIdle closes every session no lease holds, as eviction closes one: it is taken out of the director at once and
// counted as retiring until its Close returns, so a request for it loads it again beside nothing.
func (c *ModelSessionDirector[Input, Model, Output]) releaseIdle(ctx context.Context) (int, error) {
	c.mu.Lock()
	var idle []*sessionEntry[Model]
	for key, entry := range c.entries {
		select {
		case <-entry.ready:
		default:
			continue
		}
		if entry.borrowers != 0 || entry.dead {
			continue
		}
		c.evictLocked(key, entry)
		idle = append(idle, entry)
	}
	if len(idle) != 0 {
		c.notify()
	}
	c.mu.Unlock()
	var result error
	for _, entry := range idle {
		result = errors.Join(result, c.finishRetirement(entry))
	}
	return len(idle), result
}

func (c *ModelSessionDirector[Input, Model, Output]) evictLocked(key sessionKey, entry *sessionEntry[Model]) {
	entry.dead, entry.closing, entry.retiring = true, true, true
	delete(c.entries, key)
	c.evictions++
	c.retiring++
}

// Collect once so concurrent arrivals cannot extend a reclamation pass.
// Recheck the lease and its generation after reading the driver, without
// holding a director lock during a device call or a model close.
func (c *ModelSessionDirector[Input, Model, Output]) idleFor(device string, candidates []idleCandidate) []idleCandidate {
	if c.device != device {
		return candidates
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for key, entry := range c.entries {
		if entry.borrowers != 0 || entry.dead {
			continue
		}
		select {
		case <-entry.ready:
		default:
			continue
		}
		used := entry.used
		candidates = append(candidates, idleCandidate{recipe: key.recipe, used: used, evict: func(ctx context.Context) (int, error) {
			c.mu.Lock()
			if err := ctx.Err(); err != nil {
				c.mu.Unlock()
				return 0, err
			}
			if c.closed || c.entries[key] != entry || entry.borrowers != 0 || entry.dead || entry.used != used {
				c.mu.Unlock()
				return 0, nil
			}
			c.evictLocked(key, entry)
			c.notify()
			c.mu.Unlock()
			return 1, c.finishRetirement(entry)
		}})
	}
	return candidates
}
