package projector

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// llama.cpp b13584, mtmd-model.cpp and models/muse-glimmer.cpp. The
// release fixes the sparse cadence. The position table gives the window
// side independently of image_size, which sets the default token budget.
const (
	glimmerProjectorType = "muse-glimmer-1.5"
	glimmerGlobalPeriod  = 4
)

type glimmerVisionSpec struct {
	visionBackboneSpec
	Merge, Window, Adapter, Output int
}
type glimmerVisionRunner struct {
	projectorResources
	spec glimmerVisionSpec
}

func (s glimmerVisionSpec) nativeMatrices() func(gguf.TensorInfo) bool {
	return func(info gguf.TensorInfo) bool {
		return info.Type == dtype.Q8_0 && info.Name != visionPositionWeightTensor
	}
}

func readGlimmerVision(file *gguf.File) (glimmerVisionSpec, error) {
	var s glimmerVisionSpec
	if err := readRotaryVisionBackbone(file, glimmerProjectorType, &s.Output, &s.visionBackboneSpec); err != nil {
		return s, err
	}
	if err := s.validateRotary(); err != nil {
		return s, err
	}
	if err := readMetadataIntFields(file, metadataIntField{visionSpatialMergeKey, &s.Merge}); err != nil {
		return s, err
	}
	count, ok := matrixRowsInt(file.Tensor(visionPositionWeightTensor))
	if !ok || count <= 0 {
		return s, errors.New("projector: missing Glimmer position table")
	}
	s.Window = int(math.Sqrt(float64(count)))
	s.Adapter, ok = matrixRowsInt(file.Tensor(projectionFirstWeightTensor))
	if !ok || !checked.PositiveInts(s.Merge, s.Output, s.Adapter) || s.Window*s.Window != count || s.ImageSize/s.PatchSize%s.Merge != 0 || s.Hidden/s.Heads%4 != 0 {
		return s, errors.New("projector: inconsistent Glimmer geometry")
	}
	return s, nil
}

func glimmerVisionCatalog(file *gguf.File, s glimmerVisionSpec) ([]string, error) {
	width, mid := uint64(s.Hidden), uint64(s.Adapter)
	required := map[string][]uint64{
		visionPreNormWeightTensor: {width}, visionPreNormBiasTensor: {width},
		visionPostNormWeightTensor: {width}, visionPostNormBiasTensor: {width},
		projectionFirstWeightTensor: {width * uint64(s.Merge) * uint64(s.Merge), mid},
		"mm.1.weight":               {mid, mid}, projectionSecondWeightTensor: {mid, uint64(s.Output)},
	}
	addSpatialVisionEmbeddingCatalog(file, required, s.visionBackboneSpec, s.Window*s.Window, tensorOptional)
	required[visionPatchWeightTensor1] = required[visionPatchWeightTensor]
	addStandardVisionLayerCatalog(file, required, s.Layers, s.Hidden, s.Intermediate, nil, false, tensorRequired)
	return validateProjectorTensorCatalog(file, required)
}

func glimmerPromptProgram(r *glimmerVisionRunner) compiledImagePromptProgram {
	return compileFramedImagePromptProgram(imagePromptPlan{Family: "Muse Glimmer", Placeholder: "<|patch|>", PlaceholderLabel: "Glimmer patch", EmbeddingWidth: r.spec.Output},
		promptDelimiters{Prefix: "<|begin_of_text|><|start|>user<|message|>", Suffix: "<|eot|><|start|>assistant"},
		promptDelimiters{Prefix: "<|image_start|>", Suffix: "<|image_end|>"}, referenceImageEncoder(r.encode))
}

// Choose the closest aspect ratio among the neighbouring whole grids,
// preferring the larger grid on ties (mtmd-image.cpp, muse_glimmer_grid_size).
func (s glimmerVisionSpec) raster(size image.Point) (image.Point, error) {
	unit := s.PatchSize * s.Merge
	side := s.ImageSize / unit
	limit := side * side
	if size.X <= 0 || size.Y <= 0 || limit <= 0 {
		return image.Point{}, errors.New("projector: empty Glimmer image")
	}
	w, h := float64(size.X)/float64(unit), float64(size.Y)/float64(unit)
	ratio := w / h
	if w*h > float64(limit) {
		h = math.Sqrt(float64(limit) / ratio)
		w = h * ratio
	}
	best := math.Inf(1)
	var grid image.Point
	for _, y := range []int{int(math.Floor(h)), int(math.Ceil(h))} {
		for _, x := range []int{int(math.Floor(w)), int(math.Ceil(w))} {
			if x < 1 || y < 1 || x > limit/y {
				continue
			}
			d := math.Abs(float64(y)/float64(x) - float64(size.Y)/float64(size.X))
			if d < best || d == best && x*y > grid.X*grid.Y {
				grid = image.Pt(x, y)
				best = d
			}
		}
	}
	if grid.X == 0 {
		return grid, errors.New("projector: Glimmer aspect ratio exceeds the image budget")
	}
	return grid.Mul(unit), nil
}

type glimmerWindows struct {
	rasterToWindow []int
	x, y           []uint32
	lengths        []int
}

func glimmerGrid(height, width, side int) glimmerWindows {
	grid := glimmerWindows{rasterToWindow: make([]int, height*width)}
	for top := 0; top < height; top += side {
		for left := 0; left < width; left += side {
			start := len(grid.x)
			for y := top; y < min(top+side, height); y++ {
				for x := left; x < min(left+side, width); x++ {
					grid.rasterToWindow[y*width+x] = len(grid.x)
					grid.x = append(grid.x, uint32(x+1))
					grid.y = append(grid.y, uint32(y+1))
				}
			}
			grid.lengths = append(grid.lengths, len(grid.x)-start)
		}
	}
	return grid
}

func (r *glimmerVisionRunner) encode(ctx context.Context, source image.Image) (reference.Value, error) {
	s := r.spec
	target, err := s.raster(source.Bounds().Size())
	if err != nil {
		return reference.Value{}, err
	}
	resized, err := media.ResizeLikeComfyUI(source, target.X, target.Y)
	if err != nil {
		return reference.Value{}, err
	}
	input, err := patchRasterImage(resized, s.PatchSize, s.ImageMean, s.ImageStd)
	if err != nil {
		return reference.Value{}, err
	}
	merge, err := newPixelMergePlan(input.GridH, input.GridW, s.Merge)
	if err != nil {
		return reference.Value{}, err
	}
	grid := glimmerGrid(input.GridH, input.GridW, s.Window)
	b := tensor.NewBuilder()
	if r.cuda != nil {
		b.SetMulMatCompute(tensor.MulMatComputeMMQ)
	}
	g := newProjectorGraphRuntime(ctx, r.file, r.cuda, b)
	rows, width, heads := uint64(merge.inputRows), uint64(s.Hidden), uint64(s.Heads)
	stride := uint64(len(input.PixelValues)) / rows
	pixels := b.Input(visionInputTensor, dtype.F32, tensor.MustShape(stride, rows))
	g.hostFeeds[pixels] = pixelsValue(pixels, input.PixelValues)
	// Both temporal slices see the same still.
	patch := func(name string) *tensor.Tensor {
		weight := b.Reshape(g.weight(name), stride, width)
		if r.cuda == nil {
			return b.MulMat(weight, pixels)
		}
		// The reference convolves with the patches as the left matrix.
		return b.Transpose2D(b.HalfProduct(pixels, weight))
	}
	x := b.Add(patch(visionPatchWeightTensor), patch(visionPatchWeightTensor1))
	table, err := r.load(ctx, visionPositionWeightTensor)
	if err != nil {
		return reference.Value{}, err
	}
	if len(table.Data) != s.Window*s.Window*s.Hidden {
		return reference.Value{}, errors.New("projector: wrong Glimmer position width")
	}
	position := b.Input("image_position", dtype.F32, tensor.MustShape(width, rows))
	g.hostFeeds[position] = pixelsValue(position, glimmerPositions(table.Data, s.Hidden, s.Window, input.GridH, input.GridW))
	x = b.Add(x, position)
	x = b.GetRows(x, intsToUint32(inversePermutation(grid.rasterToWindow)))
	x = g.affineNorm(x, "v.pre_ln", s.LayerNormEpsilon)
	attn := compileVisionAttention(s.Hidden, s.Heads)
	// Keep the complete image grid in the flash kernel. Splitting off the
	// last window changes the half-precision reduction boundaries.
	flash := r.cuda != nil && width/heads == 96
	var blocks *tensor.Tensor
	if flash && len(grid.lengths) > 1 {
		ids := make([]float32, 0, rows)
		for id, n := range grid.lengths {
			for range n {
				ids = append(ids, float32(id))
			}
		}
		blocks = b.Input("window_ids", dtype.F32, tensor.MustShape(rows))
		g.hostFeeds[blocks] = pixelsValue(blocks, ids)
	}
	half := width / heads / 2
	// Consecutive pairs rotate independently on each axis.
	rotate := func(t *tensor.Tensor) *tensor.Tensor {
		axis := func(offset uint64, pos []uint32) *tensor.Tensor {
			part := b.GroupSlice(t, offset, half, heads, 2*half)
			return b.RoPEWithOptions(part, tensor.RoPEOptions{
				Layout: tensor.RoPELayoutNormal, MMQNormal: true, Positions: pos,
				RotaryDimensions: uint32(half), FrequencyBase: s.RopeFrequency, FrequencyScale: 1,
			})
		}
		return b.Concat(axis(0, grid.x), axis(half, grid.y), 0)
	}
	for layer := range s.Layers {
		prefix := fmt.Sprintf("v.blk.%d.", layer)
		norm := g.affineNorm(x, prefix+"ln1", s.LayerNormEpsilon)
		q, k := rotate(g.linear(norm, prefix+"attn_q")), rotate(g.linear(norm, prefix+"attn_k"))
		v := b.Reshape(g.linear(norm, prefix+"attn_v"), width/heads, heads, rows)
		var attended *tensor.Tensor
		global := layer+1 == s.Layers || (layer+1)%glimmerGlobalPeriod == 0 || len(grid.lengths) == 1
		if flash {
			opts := tensor.AttentionOptions{Scale: attn.scale(), NonCausalFlash: true}
			if !global {
				opts.BlockIDs = blocks
			}
			attended = b.AttentionWithOptions(q, k, v, opts)
		} else if global {
			attended = attn.graph(b, q, k, v)
		} else {
			// Separate calls implement the block-diagonal mask without a square buffer.
			var offset uint64
			for _, n := range grid.lengths {
				slice := func(t *tensor.Tensor) *tensor.Tensor { return b.FlatSlice(t, offset, width/heads, heads, uint64(n)) }
				part := attn.graph(b, slice(q), slice(k), slice(v))
				if attended == nil {
					attended = part
				} else {
					attended = b.Concat(attended, part, 2)
				}
				offset += uint64(n) * width
			}
		}
		x = b.Add(x, g.linear(b.Reshape(attended, width, rows), prefix+"attn_out"))
		norm = g.affineNorm(x, prefix+"ln2", s.LayerNormEpsilon)
		x = b.Add(x, g.linear(b.GELUErf(g.linear(norm, prefix+"ffn_up")), prefix+"ffn_down"))
	}
	x = g.affineNorm(x, "v.post_ln", s.LayerNormEpsilon)
	// Undo window order during gathering. Keep neighbours adjacent inside
	// each channel.
	var shuffled *tensor.Tensor
	out := uint64(merge.outputRows)
	for _, indices := range merge.indexSets {
		for i, id := range indices {
			indices[i] = uint32(grid.rasterToWindow[id])
		}
		part := b.Reshape(b.GetRows(x, indices), 1, width, out)
		if shuffled == nil {
			shuffled = part
		} else {
			shuffled = b.Concat(shuffled, part, 0)
		}
	}
	x = b.Reshape(shuffled, width*uint64(len(merge.indexSets)), out)
	for _, name := range []string{projectionFirstWeightTensor, "mm.1.weight"} {
		x = b.GELUErf(b.MulMat(g.weight(name), x))
	}
	x = b.MulMat(g.weight(projectionSecondWeightTensor), x)
	result, err := g.execute(x)
	return result[x], err
}

// Match the F32 bilinear resize in b13584's ggml-cuda/upscale.cu.
// Clamp the two samples independently. The last sample may be selected twice.
func glimmerPositions(table []float32, width, side, h, w int) []float32 {
	fma := func(a, b, c float32) float32 { return float32(math.FMA(float64(a), float64(b), float64(c))) }
	axis := func(at, n int) (int, int, float32) {
		pos := max(float32(0), fma(float32(at)+0.5, float32(side)/float32(n), -0.5))
		lo := min(side-1, int(pos))
		return lo, min(side-1, lo+1), min(float32(1), pos-float32(lo))
	}
	data := make([]float32, h*w*width)
	for y := range h {
		y0, y1, dy := axis(y, h)
		for x := range w {
			x0, x1, dx := axis(x, w)
			at := func(y, x int) []float32 { return table[(y*side+x)*width:][:width] }
			a, b, c, d := at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1)
			row := data[(y*w+x)*width:][:width]
			for j := range row {
				top := fma(a[j]*(1-dx), 1-dy, b[j]*dx*(1-dy))
				row[j] = fma(d[j]*dx, dy, fma(c[j]*(1-dx), dy, top))
			}
		}
	}
	return data
}
