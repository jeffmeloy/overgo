//go:build !linux

package processmeasure

// Cores reads nothing off Linux, the one platform measured, and says no cores, so a caller takes each processor for
// one.
func Cores() (cores int, measured bool, err error) { return 0, false, nil }
