package devicemath

import (
	"testing"
)

// Invalid bindings must fail before a worker is used or a borrowed buffer is written.
func TestGatedMLPResidentRefusals(t *testing.T) {
	for name, mutate := range map[string]func(*mlpMatW){
		"absent":             func(w *mlpMatW) { w.gate = linWeight{} },
		"host-shape":         func(w *mlpMatW) { w.gate = hostW([]float32{1, 2}) },
		"self-alias":         func(w *mlpMatW) { w.gate.gradient = w.gate.dev },
		"cross-weight-alias": func(w *mlpMatW) { w.up.gradient = w.gate.dev },
		"duplicate-gradient": func(w *mlpMatW) { w.up.gradient = w.gate.gradient },
	} {
		t.Run(name, func(t *testing.T) {
			w := mlpMatW{linWeight{dev: 1, gradient: 11}, linWeight{dev: 2, gradient: 12}, linWeight{dev: 3, gradient: 13}}
			mutate(&w)
			one := []float32{1}
			if _, err := gatedMLPBackwardTW(nil, one, w, one, one, one, one, one, 1, 1, 1); err == nil {
				t.Fatal("invalid binding accepted")
			}
		})
	}
}
