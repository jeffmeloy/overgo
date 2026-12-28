package benchmarkrecord

import (
	"errors"
	"time"

	"overgo/internal/processmeasure"
)

// GenerationTiming keeps both generation paths on the counter used by prompt
// evaluation. A separate presence bit preserves a real zero first-token reading.
type GenerationTiming struct {
	Elapsed    func() (uint64, error)
	firstToken uint64
	hasToken   bool
}

func StartGenerationTiming() GenerationTiming {
	return GenerationTiming{Elapsed: processmeasure.NewStopwatch().Elapsed}
}

func (t *GenerationTiming) Token() error {
	if t.hasToken {
		return nil
	}
	first, err := t.Elapsed()
	if err != nil {
		return err
	}
	t.firstToken, t.hasToken = first, true
	return nil
}

func (t GenerationTiming) Finish() (total, ttft, decode time.Duration, err error) {
	wall, err := t.Elapsed()
	if err != nil {
		return 0, 0, 0, err
	}
	first := wall
	if t.hasToken {
		first = t.firstToken
	}
	if first > wall {
		return 0, 0, 0, errors.New("benchmark: counter moved backwards after first token")
	}
	return time.Duration(wall), time.Duration(first), time.Duration(wall - first), nil
}
