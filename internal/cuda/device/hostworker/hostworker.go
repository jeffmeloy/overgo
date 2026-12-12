// Package hostworker starts CUDA workers that hold no device, for tests: a request runs on the worker's thread in turn,
// with an empty State, as a card's does, so a test drives what callers ask of a worker, cancelled or not, without a
// card.
package hostworker

import "overgo/internal/cuda/device"

// New starts a worker that holds no device; its Close stops it.
func New() *device.Worker {
	worker, _ := device.Start(func() (*device.State, error) { return &device.State{}, nil }, func(*device.State) error { return nil })
	return worker
}
