//go:build !amd64

package hostexpert

import "sync"

// avx2 is false off amd64: every format's rows take the scalar kernel.
func avx2() bool { return false }

var (
	iq4XSKernel = sync.OnceValue(func() rowKernel {
		return scalarKernel(iq4XSDot)
	})
	iq4NLKernel = sync.OnceValue(func() rowKernel {
		return scalarKernel(iq4NLDot)
	})
	iq3SKernel = sync.OnceValue(func() rowKernel {
		return scalarKernel(iq3SDot)
	})
	q80Kernel = sync.OnceValue(func() rowKernel {
		return scalarKernel(q80Dot)
	})
)
