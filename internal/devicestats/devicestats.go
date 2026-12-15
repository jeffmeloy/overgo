// Package devicestats holds what a device runtime reports of itself: the memory its allocations hold (now, at peak,
// by size class), the work it submitted, a card's live load, the device's memory by owner and where a model's experts
// are. internal/cuda/driver, the runners and the projector fill them; the web UI layer and the records read them
// without linking the device runtime (runtime-types-apart).
package devicestats

// MemoryStats reports the allocations made through one Library instance: the runtime's own accounting view, not the
// device's total use by other processes.
type MemoryStats struct {
	CurrentBytes uint64 `json:"currentBytes"`
	PeakBytes    uint64 `json:"peakBytes"`
	Allocations  uint64 `json:"allocations"`
	// ExpertBytes counts live slots. PeakWithoutFillingExperts is the independent high water excluding only
	// slots sized from free memory, absent when no such slots were held in this phase.
	ExpertBytes               uint64 `json:"expertBytes,omitzero"`
	PeakWithoutFillingExperts uint64 `json:"peakWithoutFillingExperts,omitzero"`
	// PeakAllocationBytes is the size of the single allocation that last
	// raised PeakBytes -- the allocation "at the crossing." It turns a
	// peak-over-budget finding from a diffuse total into one nameable
	// buffer: the size class points at which allocation to chase.
	PeakAllocationBytes uint64 `json:"peakAllocationBytes"`
	// LargestLiveBytes is the largest single live allocation, a second
	// coordinate for locating an outlier buffer.
	LargestLiveBytes uint64 `json:"largestLiveBytes"`
	// PeakLedger is the live-allocation size histogram captured at the
	// moment the peak was last raised, largest total first. It is the
	// evidence a peak-over-budget diagnosis needs: a single oversized
	// class names one buffer, while an excess spread across many small
	// classes is genuinely diffuse.
	PeakLedger []AllocationSizeClass `json:"peakLedger,omitempty"`
	// PinnedHostBytes and PeakPinnedHostBytes are the host memory this library holds pinned now and has at most: a
	// model whose experts live pinned on the host takes most of the machine's memory there (flash-next-load).
	PinnedHostBytes     uint64 `json:"pinnedHostBytes,omitzero"`
	PeakPinnedHostBytes uint64 `json:"peakPinnedHostBytes,omitzero"`
}

// AllocationSizeClass counts the live allocations of one exact size at
// the peak crossing.
type AllocationSizeClass struct {
	Bytes uint64 `json:"bytes"`
	Count uint64 `json:"count"`
}

// ExecutionStats reports the CUDA Driver API work submitted through one Library instance; its counters only rise over
// the library's life.
type ExecutionStats struct {
	KernelLaunches         uint64 `json:"kernelLaunches"`
	StreamSynchronizations uint64 `json:"streamSynchronizations"`
	// ComputeStreamSynchronizations are the waits on the stream a worker computes on, without its side streams' (the
	// copies of experts landing, the host experts' inputs read), which depend on how fast the card moved them beside
	// its neighbours; a worker's ExecutionStats fills it (replay-waits/own-waits).
	ComputeStreamSynchronizations uint64 `json:"computeStreamSynchronizations"`
	ContextSynchronizations       uint64 `json:"contextSynchronizations"`
	HostToDeviceCopies            uint64 `json:"hostToDeviceCopies"`
	HostToDeviceBytes             uint64 `json:"hostToDeviceBytes"`
	DeviceToHostCopies            uint64 `json:"deviceToHostCopies"`
	DeviceToHostBytes             uint64 `json:"deviceToHostBytes"`
	DeviceToDeviceCopies          uint64 `json:"deviceToDeviceCopies"`
	DeviceToDeviceBytes           uint64 `json:"deviceToDeviceBytes"`
	DeviceMemsets                 uint64 `json:"deviceMemsets"`
	DeviceMemsetBytes             uint64 `json:"deviceMemsetBytes"`
	GraphInstantiations           uint64 `json:"graphInstantiations"`
	GraphUpdates                  uint64 `json:"graphUpdates"`
	GraphLaunches                 uint64 `json:"graphLaunches"`
}

// CardReading is one live reading of a card's load, by the name /metrics gives it after overgo_card_.
type CardReading struct {
	Name  string
	Value float64
}
