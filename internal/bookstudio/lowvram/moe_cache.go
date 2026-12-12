package lowvram

import (
	"container/list"
	"fmt"
	"sync"
)

// ExpertKey uniquely identifies one routed MoE expert (e.g. Drama 3 qwen35moe: layer 0..39, expert 0..255).
type ExpertKey struct {
	Layer  int
	Expert int
}

// MoECacheStats tracks VRAM residency, cache hit ratio, and streamed H2D bytes for MoE execution.
type MoECacheStats struct {
	CapacitySlots  int     `json:"capacity_slots"`
	OccupiedSlots  int     `json:"occupied_slots"`
	Hits           int64   `json:"hits"`
	Misses         int64   `json:"misses"`
	Evictions      int64   `json:"evictions"`
	StreamedBytes  int64   `json:"streamed_bytes"`
	HitRate        float64 `json:"hit_rate"`
}

type cacheEntry[E any] struct {
	key   ExpertKey
	value E
	bytes int64
}

// MoEExpertCache is a VRAM-bounded LRU device cache for sparse Mixture-of-Experts weights
// (such as Drama 3's 35B-A3B qwen35moe 192/256 routed experts or Qwen3.8 Flash Next).
// When VRAM holds all experts, Hits approaches 100%; on 8-12 GB cards, hot experts stay
// resident while cold experts stream on demand via loader and evict least-recently-used slots.
type MoEExpertCache[E any] struct {
	mu       sync.Mutex
	capacity int
	loader   func(ExpertKey) (E, int64, error)
	onEvict  func(ExpertKey, E)
	order    *list.List
	items    map[ExpertKey]*list.Element
	hits     int64
	misses   int64
	evicts   int64
	streamed int64
}

// NewMoEExpertCache constructs a bounded LRU expert cache with capacity device slots.
func NewMoEExpertCache[E any](
	capacity int,
	loader func(ExpertKey) (E, int64, error),
	onEvict func(ExpertKey, E),
) (*MoEExpertCache[E], error) {
	if capacity <= 0 {
		return nil, fmt.Errorf("lowvram: MoEExpertCache capacity must be > 0, got %d", capacity)
	}
	if loader == nil {
		return nil, fmt.Errorf("lowvram: MoEExpertCache requires non-nil loader")
	}
	return &MoEExpertCache[E]{
		capacity: capacity,
		loader:   loader,
		onEvict:  onEvict,
		order:    list.New(),
		items:    make(map[ExpertKey]*list.Element, capacity),
	}, nil
}

// Acquire returns the resident device expert for key, loading and caching it on miss
// and evicting the least-recently-used expert if at VRAM capacity.
func (c *MoEExpertCache[E]) Acquire(key ExpertKey) (E, bool, error) {
	c.mu.Lock()
	if elem, ok := c.items[key]; ok {
		c.order.MoveToFront(elem)
		c.hits++
		val := elem.Value.(*cacheEntry[E]).value
		c.mu.Unlock()
		return val, true, nil
	}
	c.mu.Unlock()

	loaded, nBytes, err := c.loader(key)
	if err != nil {
		var zero E
		return zero, false, err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	// Re-check in case another goroutine loaded the same key concurrently.
	if elem, ok := c.items[key]; ok {
		c.order.MoveToFront(elem)
		c.hits++
		if c.onEvict != nil {
			c.onEvict(key, loaded)
		}
		return elem.Value.(*cacheEntry[E]).value, true, nil
	}

	c.misses++
	c.streamed += nBytes
	for c.order.Len() >= c.capacity {
		back := c.order.Back()
		if back == nil {
			break
		}
		ev := back.Value.(*cacheEntry[E])
		c.order.Remove(back)
		delete(c.items, ev.key)
		c.evicts++
		if c.onEvict != nil {
			c.onEvict(ev.key, ev.value)
		}
	}
	elem := c.order.PushFront(&cacheEntry[E]{key: key, value: loaded, bytes: nBytes})
	c.items[key] = elem
	return loaded, false, nil
}

// Stats returns a snapshot of cache residency and streaming metrics.
func (c *MoEExpertCache[E]) Stats() MoECacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	total := c.hits + c.misses
	rate := 0.0
	if total > 0 {
		rate = float64(c.hits) / float64(total)
	}
	return MoECacheStats{
		CapacitySlots: c.capacity,
		OccupiedSlots: c.order.Len(),
		Hits:          c.hits,
		Misses:        c.misses,
		Evictions:     c.evicts,
		StreamedBytes: c.streamed,
		HitRate:       rate,
	}
}

// ReleaseAll evicts every cached expert cleanly (e.g. on stage swap).
func (c *MoEExpertCache[E]) ReleaseAll() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for e := c.order.Front(); e != nil; e = e.Next() {
		ent := e.Value.(*cacheEntry[E])
		if c.onEvict != nil {
			c.onEvict(ent.key, ent.value)
		}
	}
	c.order.Init()
	clear(c.items)
}

// PlanMoEScaling derives the exact expert-cache capacity and estimated per-token H2D stall
// for a sparse MoE model (e.g. Drama 3 35B-A3B or Qwen3.8 Flash Next) under a VRAM budget.
type MoEScalingPlan struct {
	TotalExperts        int     `json:"total_experts"`
	ResidentExpertSlots int     `json:"resident_expert_slots"`
	FullyResident       bool    `json:"fully_resident"`
	ExpertSizeMiB       float64 `json:"expert_size_mib"`
	CacheBudgetGB       float64 `json:"cache_budget_gb"`
	EstimatedMissMS     float64 `json:"estimated_miss_ms"`
}

// DeriveMoEScalingPlan computes how many routed experts fit in VRAM after reserving
// shared/attention/codec/activation memory, plus per-expert transfer time at h2dGBs.
func DeriveMoEScalingPlan(
	vramBudgetGB float64,
	fixedResidentGB float64,
	layers int,
	expertsPerLayer int,
	expertSizeMiB float64,
	h2dGBs float64,
) MoEScalingPlan {
	if h2dGBs <= 0 {
		h2dGBs = 11.5 // measured Colab L4 pinned H2D baseline
	}
	totalExperts := layers * expertsPerLayer
	availGB := vramBudgetGB*0.90 - fixedResidentGB
	if availGB < 0.25 {
		availGB = 0.25
	}
	slots := int((availGB * 1024.0) / expertSizeMiB)
	if slots < 8 {
		slots = 8
	}
	full := slots >= totalExperts
	if full {
		slots = totalExperts
	}
	missMS := (expertSizeMiB / 1024.0) / h2dGBs * 1000.0
	return MoEScalingPlan{
		TotalExperts:        totalExperts,
		ResidentExpertSlots: slots,
		FullyResident:       full,
		ExpertSizeMiB:       expertSizeMiB,
		CacheBudgetGB:       availGB,
		EstimatedMissMS:     missMS,
	}
}
