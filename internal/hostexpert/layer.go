package hostexpert

// Expert is one routed expert's work in a layer on the host: its gate
// and up weights, IQ4_XS rows of the hidden width, intermediate rows each;
// its down weights, IQ4_NL rows of the intermediate width, hidden rows each;
// the Q8_K activations of the tokens routed to it, each split in two
// (quantizeSplitQ8K); and where each token's
// down product goes, hidden values a token.
type Expert struct {
	Gate, Up, Down []byte
	Activations    [][]byte
	Out            [][]float32
}

// layerSpan is how many rows a task of a layer computes: enough that a
// task's cost outweighs taking it, few enough that a layer's tasks outnumber
// the workers.
const layerSpan = 64

// callerQuantizedRows and callerActivationRows are the most rows the caller quantizes itself rather than hand them to
// the workers: Flash-Next's intermediate rows of 640 values quantize in about 1.8 us each and its activation rows of
// 2,560 in about 3.5 us, against about 2 us to hand a batch over, so a window's one or two of the first and its single
// token's activations are the caller's (a 4-token window's activations on the caller cost a layer 14 us, on the workers
// about 5): the caller keeps the rows whose quantizing costs less than handing them over.
const (
	callerQuantizedRows  = 2
	callerActivationRows = 1
)

// layerScratch holds a layer's intermediate values, each token's gate and up
// products and its activations quantized, grown to the largest layer and kept
// between layers.
type layerScratch struct {
	gates, ups []float32
	quantized  []byte
	// downs are the second halves' down products (quantizeSplitQ8K), which a token's own output sums.
	downs []float32
	// firsts and the rows are the call's bookkeeping, kept so a decode window's layer allocates nothing.
	firsts           []int
	gateRows, upRows [][]float32
	quantizedRows    [][]byte
	partRows         [][]byte
	downRows         [][]float32
	// kernels are each task's row kernel scratch.
	kernels []kernelScratch
}

// Layer computes each expert's down products of its tokens, Strata's native_expert order with each quantized row split
// in two (quantizeSplitQ8K): the gate and up rows against both halves of each token's activations, summed,
// activation(gate, up) of each, those split as Q8_0, and the down rows against both halves, summed, each of the three
// spread across the pool's workers, the banks stored as formats says. A row's product with the two halves stands about
// 250 times nearer its product with the values than with the first half alone, as near as the card's: with the first
// alone, ggml's CPU arithmetic, Flash-Next's host experts stood sixty times the card's distance from the f32 reference
// and flipped an exact projection answer with the card's free memory (flashnext-projection-exact). Each weight row is
// read once for both halves. A pool computes one layer at a time.
func (p *Pool) Layer(experts []Expert, formats Formats, hidden, intermediate int, activation func(gate, up float32) float32) error {
	scratch, call := &p.scratch, &p.call
	if !Supported(formats, hidden, intermediate) {
		return errFormats
	}
	*call = layerCall{experts: experts, hidden: hidden, intermediate: intermediate, activation: activation,
		gateRows: rowsOf[formats.Gate], upRows: rowsOf[formats.Up], downRows: rowsOf[formats.Down]}
	firsts := growTo(&scratch.firsts, len(experts)+1)
	firsts[0] = 0
	for index, work := range experts {
		if len(work.Out) != len(work.Activations) {
			return errShape
		}
		firsts[index+1] = firsts[index] + len(work.Activations)
	}
	tokens := firsts[len(experts)]
	rows := splitParts * tokens
	activationBytes, quantizedBytes := Q8KBytes(hidden)/splitParts, call.quantizedBytes()
	if len(scratch.gates) < rows*intermediate {
		scratch.gates, scratch.ups = make([]float32, rows*intermediate), make([]float32, rows*intermediate)
	}
	if len(scratch.quantized) < rows*quantizedBytes {
		scratch.quantized = make([]byte, rows*quantizedBytes)
	}
	if len(scratch.downs) < tokens*hidden {
		scratch.downs = make([]float32, tokens*hidden)
	}
	gates, ups, quantized := growTo(&scratch.gateRows, rows), growTo(&scratch.upRows, rows), growTo(&scratch.quantizedRows, rows)
	parts, downs := growTo(&scratch.partRows, rows), growTo(&scratch.downRows, rows)
	for row := range rows {
		gates[row] = scratch.gates[row*intermediate : (row+1)*intermediate]
		ups[row] = scratch.ups[row*intermediate : (row+1)*intermediate]
		quantized[row] = scratch.quantized[row*quantizedBytes : (row+1)*quantizedBytes]
	}
	// A token's rows are its two halves, the values' first: its activations' and, of its down products, its own
	// output's and the scratch the second half's go to.
	for index, work := range experts {
		for token, activations := range work.Activations {
			if len(activations) != splitParts*activationBytes {
				return errShape
			}
			at := firsts[index] + token
			parts[splitParts*at], parts[splitParts*at+1] = activations[:activationBytes], activations[activationBytes:]
			downs[splitParts*at], downs[splitParts*at+1] = work.Out[token], scratch.downs[at*hidden:(at+1)*hidden]
		}
	}
	if err := p.run(p.split(intermediate, len(experts)), p.tasks.gateUp); err != nil {
		return err
	}
	// A decode window's few rows are quantized by the caller between the phases, as Strata's host quantizes them
	// between its split phases, where handing them to the workers took longer than the rows; a prompt's many are spread
	// across the workers.
	if tokens <= callerQuantizedRows {
		for token := range tokens {
			if err := p.quantizeTask(token); err != nil {
				return err
			}
		}
	} else if err := p.run(tokens, p.tasks.quantize); err != nil {
		return err
	}
	return p.run(p.split(hidden, len(experts)), p.tasks.down)
}

// layerCall is what a pool's tasks compute: a layer's experts, widths, activation and rows of each format, the rows a
// task of the phase takes (span) and the tasks an expert's phase is (spans); or QuantizeQ8K's rows of values and
// blocks. Its tasks are the pool's methods, bound once, so a layer's phases make no closures.
type layerCall struct {
	experts                    []Expert
	hidden, intermediate       int
	activation                 func(gate, up float32) float32
	gateRows, upRows, downRows rowFunction
	span, spans                int
	values                     [][]float32
	blocks                     [][]byte
}

// quantizedBytes is a row of the intermediate values quantized as Q8_0, one of a split token's two.
func (c *layerCall) quantizedBytes() int {
	return c.intermediate / blockValues * q80BlockBytes
}

// gateUpTask computes a task's gate and up rows of its expert against both halves of each of its tokens, and the
// activation of each sum.
func (p *Pool) gateUpTask(task int) error {
	call, scratch := &p.call, &p.scratch
	expert, first := task/call.spans, task%call.spans*call.span
	end := min(first+call.span, call.intermediate)
	work := call.experts[expert]
	from, to := splitParts*scratch.firsts[expert], splitParts*scratch.firsts[expert+1]
	gate, up, parts := scratch.gateRows[from:to], scratch.upRows[from:to], scratch.partRows[from:to]
	if err := call.gateRows(work.Gate, call.hidden, parts, gate, first, end, &scratch.kernels[task]); err != nil {
		return err
	}
	if err := call.upRows(work.Up, call.hidden, parts, up, first, end, &scratch.kernels[task]); err != nil {
		return err
	}
	for token := 0; token < len(gate); token += splitParts {
		for row := first; row < end; row++ {
			gate[token][row] = call.activation(gate[token][row]+gate[token+1][row], up[token][row]+up[token+1][row])
		}
	}
	return nil
}

// quantizeTask quantizes a token's activated intermediate values in two halves as Q8_0.
func (p *Pool) quantizeTask(token int) error {
	at, quantizedBytes := splitParts*token, p.call.quantizedBytes()
	return quantizeSplitQ80(p.scratch.gateRows[at], p.scratch.quantized[at*quantizedBytes:(at+splitParts)*quantizedBytes])
}

// downTask computes a task's down rows of its expert against both halves of each of its tokens' quantized values,
// summed into the token's output.
func (p *Pool) downTask(task int) error {
	call, scratch := &p.call, &p.scratch
	expert, first := task/call.spans, task%call.spans*call.span
	end := min(first+call.span, call.hidden)
	from, to := splitParts*scratch.firsts[expert], splitParts*scratch.firsts[expert+1]
	out := scratch.downRows[from:to]
	if err := call.downRows(call.experts[expert].Down, call.intermediate, scratch.quantizedRows[from:to], out, first, end, &scratch.kernels[task]); err != nil {
		return err
	}
	for token := 0; token < len(out); token += splitParts {
		for row := first; row < end; row++ {
			out[token][row] += out[token+1][row]
		}
	}
	return nil
}

// split sets how many of a phase's rows of each expert a task computes, the call's span, and answers the phase's
// tasks: layerSpan rows, or fewer where its tasks would not reach every worker (or the pool's tasks a thread), as one
// decode token's expert's would not.
func (p *Pool) split(rows, experts int) int {
	tasks := p.workers
	if p.tasksPerThread > 0 {
		tasks = p.tasksPerThread * (p.workers + 1)
	}
	p.call.span = min(layerSpan, max(1, (rows*experts+tasks-1)/tasks))
	p.call.spans = (rows + p.call.span - 1) / p.call.span
	growTo(&p.scratch.kernels, experts*p.call.spans)
	return experts * p.call.spans
}

// growTo answers the first n of the slice at s, grown first where it holds fewer.
func growTo[T any](s *[]T, n int) []T {
	if cap(*s) < n {
		*s = make([]T, n)
	}
	return (*s)[:n]
}
