package sampling

import (
	"fmt"
	"math"

	"overgo/internal/tensor/dtype"
)

// comfyUniPCTerminalSigma replaces a trailing zero sigma in ComfyUI's
// sample_unipc so log-SNR lambda = -log(t) remains finite on the final step.
const comfyUniPCTerminalSigma = 0.001

// ComfyUniPCSampler implements ComfyUI's order-3 BH1 multistep UniPC flow
// sampler (comfy/extra_samplers/uni_pc.py sample_unipc, variant="bh1",
// predict_x0=True, lower_order_final=True) over ComfyUI's SigmaConvert schedule.
type ComfyUniPCSampler struct {
	sigmas    []float32
	timesteps []float64
	maxOrder  int
	stepIndex int
	xCurr     []float32
	xPrev     []float32
	x0Scratch []float32
	modelPrev [][]float32
	tPrev     []float64
	d1Scratch [][]float64
}

// NewComfyUniPCSampler validates sigmas and allocates bounded state for ComfyUI's
// BH1 multistep UniPC sampler.
func NewComfyUniPCSampler(sigmas []float32, elements int) (*ComfyUniPCSampler, error) {
	if elements <= 0 {
		return nil, fmt.Errorf("comfy unipc sampler: invalid elements=%d", elements)
	}
	if err := ValidateFlowSigmas(sigmas); err != nil {
		return nil, fmt.Errorf("comfy unipc sampler: %w", err)
	}
	steps := len(sigmas) - 1
	timesteps := make([]float64, len(sigmas))
	for i, s := range sigmas {
		timesteps[i] = float64(s)
	}
	if timesteps[steps] == 0 {
		timesteps[steps] = comfyUniPCTerminalSigma
	}
	maxOrder := min(3, max(1, steps-1))
	d1 := make([][]float64, maxOrder-1)
	for i := range d1 {
		d1[i] = make([]float64, elements)
	}
	return &ComfyUniPCSampler{
		sigmas:    append([]float32(nil), sigmas...),
		timesteps: timesteps,
		maxOrder:  maxOrder,
		xCurr:     make([]float32, elements),
		xPrev:     make([]float32, elements),
		x0Scratch: make([]float32, elements),
		d1Scratch: d1,
	}, nil
}

// Sigmas returns the sampler's sigma schedule with its terminal knot last.
func (p *ComfyUniPCSampler) Sigmas() []float64 { return dtype.ConvertSlice[float64](p.sigmas) }

func sigmaConvertAlpha(t float64) float64  { return 1.0 / math.Sqrt(t*t+1.0) }
func sigmaConvertStd(t float64) float64    { return t / math.Sqrt(t*t+1.0) }
func sigmaConvertLambda(t float64) float64 { return -math.Log(t) }

func (p *ComfyUniPCSampler) stepOrder(targetStep int) int {
	steps := len(p.sigmas) - 1
	return min(p.maxOrder, targetStep, steps+1-targetStep)
}

// Step consumes the guided velocity at the current sample and writes the next
// CONST-scaled sample into output (or the final denoised latent on the last step).
func (p *ComfyUniPCSampler) Step(output, sample, modelOutput []float32) error {
	if p == nil || len(p.sigmas) < 2 {
		return fmt.Errorf("comfy unipc sampler is nil")
	}
	elements := len(p.xCurr)
	if len(output) != elements || len(sample) != elements || len(modelOutput) != elements {
		return fmt.Errorf("comfy unipc sampler: buffer lengths %d/%d/%d differ from %d", len(output), len(sample), len(modelOutput), elements)
	}
	steps := len(p.sigmas) - 1
	if p.stepIndex >= steps {
		return fmt.Errorf("comfy unipc sampler: step index %d past schedule", p.stepIndex)
	}

	t := p.timesteps[p.stepIndex]
	// ComfyUI CONST model_fn returns x0 = sample - t * v_guided.
	for i := range p.x0Scratch {
		p.x0Scratch[i] = float32(float64(sample[i]) - t*float64(modelOutput[i]))
	}

	if p.stepIndex == 0 {
		alpha0 := sigmaConvertAlpha(t)
		for i, v := range sample {
			p.xCurr[i] = float32(float64(v) * alpha0)
		}
		p.pushHistory(p.x0Scratch, t)
	} else {
		corrOrder := p.stepOrder(p.stepIndex)
		if err := p.bhUpdate(p.xCurr, p.xPrev, t, corrOrder, p.x0Scratch); err != nil {
			return err
		}
		p.pushHistory(p.x0Scratch, t)
	}

	nextStep := p.stepIndex + 1
	tNext := p.timesteps[nextStep]
	predOrder := p.stepOrder(nextStep)
	copy(p.xPrev, p.xCurr)
	if err := p.bhUpdate(p.xCurr, p.xPrev, tNext, predOrder, nil); err != nil {
		return err
	}
	invAlpha := 1.0 / sigmaConvertAlpha(tNext)
	for i, v := range p.xCurr {
		output[i] = float32(float64(v) * invAlpha)
	}
	p.stepIndex++
	return nil
}

func (p *ComfyUniPCSampler) pushHistory(x0 []float32, t float64) {
	if len(p.modelPrev) < p.maxOrder {
		buf := make([]float32, len(x0))
		copy(buf, x0)
		p.modelPrev = append(p.modelPrev, buf)
		p.tPrev = append(p.tPrev, t)
		return
	}
	reused := p.modelPrev[0]
	copy(p.modelPrev, p.modelPrev[1:])
	copy(p.tPrev, p.tPrev[1:])
	copy(reused, x0)
	p.modelPrev[p.maxOrder-1] = reused
	p.tPrev[p.maxOrder-1] = t
}

// bhUpdate executes ComfyUI's multistep_uni_pc_bh_update (variant="bh1",
// predict_x0=True). When x0Correct is nil it computes the predictor; when
// non-nil it computes the corrector using x0Correct as model_t.
func (p *ComfyUniPCSampler) bhUpdate(dst, x []float32, t float64, order int, x0Correct []float32) error {
	last := len(p.modelPrev) - 1
	tPrev0 := p.tPrev[last]
	modelPrev0 := p.modelPrev[last]
	lambdaPrev0 := sigmaConvertLambda(tPrev0)
	lambdaT := sigmaConvertLambda(t)
	stdPrev0, stdT := sigmaConvertStd(tPrev0), sigmaConvertStd(t)
	alphaT := sigmaConvertAlpha(t)
	h := lambdaT - lambdaPrev0

	rks := make([]float64, order)
	for i := 1; i < order; i++ {
		tPrevI := p.tPrev[last-i]
		modelPrevI := p.modelPrev[last-i]
		rk := (sigmaConvertLambda(tPrevI) - lambdaPrev0) / h
		rks[i-1] = rk
		d1 := p.d1Scratch[i-1]
		for k := range d1 {
			d1[k] = (float64(modelPrevI[k]) - float64(modelPrev0[k])) / rk
		}
	}
	rks[order-1] = 1.0

	hh := -h
	hPhi1 := math.Expm1(hh)
	hPhiK := hPhi1/hh - 1.0
	bh := hh // variant == "bh1"

	mat := make([][]float64, order)
	rhs := make([]float64, order)
	fact := 1.0
	for i := 1; i <= order; i++ {
		row := make([]float64, order)
		for j, rk := range rks {
			row[j] = math.Pow(rk, float64(i-1))
		}
		mat[i-1] = row
		rhs[i-1] = hPhiK * fact / bh
		fact *= float64(i + 1)
		hPhiK = hPhiK/hh - 1.0/fact
	}

	var rhos []float64
	var err error
	if x0Correct == nil {
		if order == 2 {
			rhos = []float64{0.5}
		} else if order > 2 {
			rhos, err = solveSmallLinear(mat[:order-1], rhs[:order-1], order-1)
			if err != nil {
				return err
			}
		}
	} else {
		if order == 1 {
			rhos = []float64{0.5}
		} else {
			rhos, err = solveSmallLinear(mat, rhs, order)
			if err != nil {
				return err
			}
		}
	}

	xScale := stdT / stdPrev0
	m0Scale := alphaT * hPhi1
	bhScale := alphaT * bh
	for k := range dst {
		xt := xScale*float64(x[k]) - m0Scale*float64(modelPrev0[k])
		res := 0.0
		for j := range order - 1 {
			res += rhos[j] * p.d1Scratch[j][k]
		}
		if x0Correct != nil {
			res += rhos[order-1] * (float64(x0Correct[k]) - float64(modelPrev0[k]))
		}
		dst[k] = float32(xt - bhScale*res)
	}
	return nil
}

// solveSmallLinear solves an n x n linear system (n <= 3) via Gaussian
// elimination with partial pivoting.
func solveSmallLinear(mat [][]float64, rhs []float64, n int) ([]float64, error) {
	a := make([][]float64, n)
	b := make([]float64, n)
	for i := range n {
		a[i] = append([]float64(nil), mat[i][:n]...)
		b[i] = rhs[i]
	}
	for col := range n {
		pivot := col
		for row := col + 1; row < n; row++ {
			if math.Abs(a[row][col]) > math.Abs(a[pivot][col]) {
				pivot = row
			}
		}
		if math.Abs(a[pivot][col]) < 1e-18 {
			return nil, fmt.Errorf("comfy unipc sampler: singular %dx%d Vandermonde system", n, n)
		}
		a[col], a[pivot] = a[pivot], a[col]
		b[col], b[pivot] = b[pivot], b[col]
		for row := col + 1; row < n; row++ {
			factor := a[row][col] / a[col][col]
			for j := col; j < n; j++ {
				a[row][j] -= factor * a[col][j]
			}
			b[row] -= factor * b[col]
		}
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		sum := b[i]
		for j := i + 1; j < n; j++ {
			sum -= a[i][j] * x[j]
		}
		x[i] = sum / a[i][i]
	}
	return x, nil
}
