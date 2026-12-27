package devicestats

import "errors"

// ExpertPlacement is where a residency's experts are and where its runs found the experts they routed.
//   - experts are blobs, a layer's banks' expert once; bytes are slot bytes, card memory and pinned host memory;
//     HostExperts and HostBytes count every pinned copy, a card expert's too, so they overlap CardExperts and
//     CardBytes, except the CardOnlyExperts the machine's commit left without one (HomeExperts)
//   - Routes counts the experts the runs' routes named, a bank's expert once a run
//   - CardRoutes counts those a run read on the card, and the rest it read over the PCIe link
//   - LoadCardExperts counts the experts the load placed on the card, few when it found the card held
//
// A run's routes count when the next run starts, because the residency reads them only between runs.
type ExpertPlacement struct {
	CardExperts, HostExperts uint64
	CardBytes, HostBytes     uint64
	Routes, CardRoutes       uint64
	LoadCardExperts          uint64
	CardOnlyExperts          uint64 `json:",omitzero"`
	CardOnlyBytes            uint64 `json:",omitzero"`
}

// DeviceMemory is the served device's memory: the driver's total and free
// bytes, the runner's live bytes by owner, largest share first, and, for a
// model whose experts are file-backed, where its experts are.
type DeviceMemory struct {
	TotalBytes uint64              `json:"total_bytes"`
	FreeBytes  uint64              `json:"free_bytes"`
	Owners     []DeviceMemoryOwner `json:"owners"`
	Experts    *ExpertPlacement    `json:"experts,omitempty"`
}

// ErrNoDeviceWorker refuses a reading of a runner holding no device worker: parked, or never on the card (one whose
// weights stay on the host).
var ErrNoDeviceWorker = errors.New("inference: CUDA worker is unavailable")

// DeviceMemoryOwner is one owner of the runner's live device bytes.
type DeviceMemoryOwner struct {
	Name  string `json:"name"`
	Bytes uint64 `json:"bytes"`
}

// Fits checks a complete load budget, including its margin and reserve,
// before and after parking the served model. A live free reading suffices
// for the first decision. Reject impossible sums before offering to park.
func (memory DeviceMemory) Fits(need uint64) (beside, alone bool) {
	if memory.FreeBytes > memory.TotalBytes || need > memory.TotalBytes {
		return false, false
	}
	if need <= memory.FreeBytes {
		return true, true
	}
	released := memory.FreeBytes
	for _, owner := range memory.Owners {
		if owner.Bytes > memory.TotalBytes-released {
			return false, false
		}
		released += owner.Bytes
	}
	return false, need <= released
}
