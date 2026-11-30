//go:build !windows

package driver

// commitReservation is a no-op on Linux, where the CUDA driver does not require
// a VirtualAlloc page-file reservation before card or pinned host allocations.
type commitReservation struct{}

// ReserveCommit is a no-op on Linux.
func (l *Library) ReserveCommit(uint64) error { return nil }

// handOver is a no-op on Linux.
func (l *Library) handOver(uint64) {}

// ReleaseCommit is a no-op on Linux.
func (l *Library) ReleaseCommit(uint64) error { return nil }

// Commit reports the machine's available memory/commit on Linux.
func (l *Library) Commit() (Commit, error) { return MachineCommit() }
