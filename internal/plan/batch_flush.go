package plan

import (
	"errors"
	"fmt"
	"time"

	"overgo/internal/textcheck"
	"overgo/internal/worklease"
)

// BatchFlush bounds one keyed batch; flush when any bound is met; every bound
// explicit, none defaulted; keys never mix.
type BatchFlush struct {
	Key         string `json:"key"`
	MaxSize     int    `json:"max_size"`
	MaxInterval string `json:"max_interval"`
	MaxBytes    int64  `json:"max_bytes"`
}

// Interval validates the declaration and returns its elapsed-time bound.
func (f BatchFlush) Interval() (time.Duration, error) {
	interval, err := time.ParseDuration(f.MaxInterval)
	if err != nil || min(int64(interval), int64(f.MaxSize), f.MaxBytes) <= 0 || !textcheck.LowerIdentifier(f.Key, worklease.AutomationTextMaxBytes) {
		return 0, errors.Join(err, fmt.Errorf("plan: batch flush requires a valid key and positive bounds: %+v", f))
	}
	return interval, nil
}
