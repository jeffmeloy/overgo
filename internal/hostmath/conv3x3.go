package hostmath

import "overgo/internal/tensor/dtype"

// conv3x3Kernel and conv3x3Radius are a 3x3 convolution's side and the reach of its taps from their centre.
const conv3x3Kernel, conv3x3Radius = 3, 1

// Conv2dSame3x3 is an NCHW 3x3 stride-1 same-padded convolution, each plane accumulated in float64, parallel over
// (batch, out-channel) planes: the image trainers' one home for it (SQA-727).
func Conv2dSame3x3(x, weight, bias []float32, b, cin, cout, h, w int) []float32 {
	out := make([]float32, b*cout*h*w)
	kernelElems := conv3x3Kernel * conv3x3Kernel
	plane := h * w
	ParallelRangeF64(b*cout, plane*cin*kernelElems, func(lo, hi int) {
		acc := make([]float64, plane)
		for owner := lo; owner < hi; owner++ {
			bi, co := owner/cout, owner%cout
			fill := 0.0
			if bias != nil {
				fill = float64(bias[co])
			}
			for i := range acc {
				acc[i] = fill
			}
			wco := co * cin * kernelElems
			for ci := range cin {
				xb := (bi*cin + ci) * plane
				wc := wco + ci*kernelElems
				for di := -conv3x3Radius; di <= conv3x3Radius; di++ {
					iLo, iHi := 0, h
					if di < 0 {
						iLo = -di
					} else if di > 0 {
						iHi = h - di
					}
					for dj := -conv3x3Radius; dj <= conv3x3Radius; dj++ {
						wv := float64(weight[wc+(di+conv3x3Radius)*conv3x3Kernel+(dj+conv3x3Radius)])
						jLo, jHi := 0, w
						if dj < 0 {
							jLo = -dj
						} else if dj > 0 {
							jHi = w - dj
						}
						if jLo >= jHi {
							continue
						}
						for i := iLo; i < iHi; i++ {
							dst := acc[i*w+jLo : i*w+jHi]
							src := x[xb+(i+di)*w+jLo+dj : xb+(i+di)*w+jHi+dj]
							for k, v := range src {
								dst[k] += float64(v) * wv
							}
						}
					}
				}
			}
			ob := (bi*cout + co) * plane
			for i, v := range acc {
				out[ob+i] = float32(v)
			}
		}
	})
	return out
}

// UpsampleNearest2x is an NCHW nearest-neighbour 2x upsample.
func UpsampleNearest2x(x []float32, b, c, h, w int) []float32 {
	oh, ow := 2*h, 2*w
	out := make([]float32, b*c*oh*ow)
	for bi := range b {
		for ci := range c {
			ib := (bi*c + ci) * h * w
			ob := (bi*c + ci) * oh * ow
			for i := range oh {
				for j := range ow {
					out[ob+i*ow+j] = x[ib+(i/2)*w+(j/2)]
				}
			}
		}
	}
	return out
}

// Conv2dSame3x3Backward is Conv2dSame3x3's VJP: the input's gradient, and the weight's and bias's accumulated in
// float64; parallel over input channels (dx indexed by (b,cin), dW by (cout,cin,tap): worker writes are disjoint).
func Conv2dSame3x3Backward(x, weight, dOut []float32, b, cin, cout, h, w int) (dx []float32, dW, dB []float64) {
	kernelElems := conv3x3Kernel * conv3x3Kernel
	plane := h * w
	dxf := make([]float64, b*cin*plane)
	dWf := make([]float64, cout*cin*kernelElems)
	dBf := make([]float64, cout)
	for bi := range b {
		for co := range cout {
			gb := (bi*cout + co) * plane
			var biasSum float64
			for _, g := range dOut[gb : gb+plane] {
				biasSum += float64(g)
			}
			dBf[co] += biasSum
		}
	}
	ParallelRangeF64(cin, 2*b*cout*plane*kernelElems, func(ciLo, ciHi int) {
		for ci := ciLo; ci < ciHi; ci++ {
			for bi := range b {
				xb := (bi*cin + ci) * plane
				for co := range cout {
					gb := (bi*cout + co) * plane
					wc := co*cin*kernelElems + ci*kernelElems
					for di := -conv3x3Radius; di <= conv3x3Radius; di++ {
						iLo, iHi := 0, h
						if di < 0 {
							iLo = -di
						} else if di > 0 {
							iHi = h - di
						}
						for dj := -conv3x3Radius; dj <= conv3x3Radius; dj++ {
							wi := wc + (di+conv3x3Radius)*conv3x3Kernel + (dj + conv3x3Radius)
							wv := float64(weight[wi])
							jLo, jHi := 0, w
							if dj < 0 {
								jLo = -dj
							} else if dj > 0 {
								jHi = w - dj
							}
							if jLo >= jHi {
								continue
							}
							span := jHi - jLo
							var weightAcc float64
							for i := iLo; i < iHi; i++ {
								gRow := dOut[gb+i*w+jLo : gb+i*w+jHi]
								off := xb + (i+di)*w + jLo + dj
								xRow := x[off : off+span]
								dxRow := dxf[off : off+span]
								for k, gv := range gRow {
									g := float64(gv)
									weightAcc += g * float64(xRow[k])
									dxRow[k] += g * wv
								}
							}
							dWf[wi] += weightAcc
						}
					}
				}
			}
		}
	})
	return dtype.Float64SliceToFloat32(dxf), dWf, dBf
}

// UpsampleNearest2xBackward is UpsampleNearest2x's VJP, a 2x2 sum-pool.
func UpsampleNearest2xBackward(dOut []float32, b, c, h, w int) []float32 {
	oh, ow := 2*h, 2*w
	dx := make([]float32, b*c*h*w)
	for bi := range b {
		for ci := range c {
			ob := (bi*c + ci) * oh * ow
			ib := (bi*c + ci) * h * w
			for i := range oh {
				for j := range ow {
					dx[ib+(i/2)*w+(j/2)] += dOut[ob+i*ow+j]
				}
			}
		}
	}
	return dx
}
