//go:build !linux

package processmeasure

// Cores reads nothing off Linux, the one platform measured, and says no cores, so a caller takes each processor for
// one.
func Cores() (cores int, measured bool, err error) { return 0, false, nil }

// CacheCores reads nothing off Linux, and says no cores share a cache, so a caller takes the cores for one cache.
func CacheCores() (cores int, measured bool, err error) { return 0, false, nil }
