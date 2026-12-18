package evaluation

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/runrecord"
)

// pilotInputs are aligned rows of only the two open roles. Rows
// stay in declaration order for reproducible means and family summaries.
type pilotInputs struct {
	source, target [][]float64
	families       []string
}

func capturedValues[T float32 | float64](data []byte, width, position int) []T {
	row := make([]T, width)
	at := position * width * binaryschema.Uint32Bytes
	for i := range row {
		row[i] = T(binaryschema.LittleEndian.Float32(data[at:]))
		at += binaryschema.Uint32Bytes
	}
	return row
}

// complete requires a match at every increasing byte boundary. With no
// exclusions, both tokenizers must advance at each pair, including template rows.
func (p pilotPair) complete() bool {
	n := len(p.Pairs)
	if n == 0 || n != len(p.Donor.IDs) || n != len(p.Native.IDs) || n != len(p.Content) || n != len(p.Native.Ends) || len(p.Excluded) != 0 || !slices.Equal(p.Donor.Ends, p.Native.Ends) {
		return false
	}
	for i, pair := range p.Pairs {
		if pair != [2]int{i, i} || p.Native.Ends[i] <= 0 || i > 0 && p.Native.Ends[i] <= p.Native.Ends[i-1] {
			return false
		}
	}
	return true
}

func (q QualifiedRelease) splitRows(r pilotRequests, donor, native captureRows) (fit, dev pilotInputs, err error) {
	return q.alignedRows(r, donor, native, false)
}

func (q QualifiedRelease) alignedRows(r pilotRequests, donor, native captureRows, includeTemplate bool) (fit, dev pilotInputs, err error) {
	if !r.Negative.complete() || r.Negative.Case.Valid() || slices.Contains(r.Negative.Content, true) {
		return fit, dev, errors.New("evaluation: incomplete negative control")
	}
	at := 1 // matrix zero encodes the empty negative prompt
	for _, part := range []struct {
		view  composition.SearchView
		pairs []pilotPair
		rows  *pilotInputs
	}{{composition.FitView, r.Fit, &fit}, {composition.DevelopmentView, r.Development, &dev}} {
		families := map[artifact.ID]string{}
		for _, f := range q.slice.Declaration.Families {
			if f.View == part.view.View() {
				for _, id := range f.Cases {
					families[id] = f.Family
				}
			}
		}
		for _, pair := range part.pairs {
			family := families[pair.Case]
			if family == "" || !pair.complete() || !slices.Contains(pair.Content, true) {
				return fit, dev, errors.New("evaluation: missing or foreign fit case")
			}
			delete(families, pair.Case)
			for i, indices := range pair.Pairs {
				if !includeTemplate && !pair.Content[i] {
					continue
				}
				x, y := capturedValues[float64](donor.Matrices[at], q.donorWidth, indices[0]), capturedValues[float64](native.Matrices[at], q.nativeWidth, indices[1])
				part.rows.source = append(part.rows.source, x)
				part.rows.target = append(part.rows.target, y)
				part.rows.families = append(part.rows.families, family)
			}
			at++
		}
		if len(families) > 0 || len(part.rows.source) == 0 {
			return fit, dev, errors.New("evaluation: incomplete conditioning view")
		}
	}
	return fit, dev, nil
}

// readStage checks a supplied capture ID against the current request and the producing operation.
func (s captureSource) readStage(ctx context.Context, reader artifact.Reader, id artifact.ID, seq [][]int, fit int) (captureSource, captureRows, error) {
	var rows captureRows
	content, err := artifact.RequireTypedContent(ctx, reader, id)
	if err != nil {
		return s, rows, err
	}
	stage, err := runrecord.ParseStageReceipt(content.Data)
	if err != nil || stage.ID != id || stage.State != runrecord.StageCompleted {
		return s, rows, errors.Join(err, errors.New("evaluation: incomplete capture stage"))
	}
	source, err := artifact.RequireJSON[captureSource](ctx, reader, captureInput, stage.Operation)
	if err != nil {
		return s, rows, err
	}
	if s.Build == "" {
		s.Build, s.Environment = source.Build, source.Environment
	}
	if source != s || s.Build == "" {
		return s, rows, errors.New("evaluation: different capture build, recipe, environment or requests")
	}
	if _, err := runrecord.RequireEnvironment(ctx, reader, s.Environment); err != nil {
		return s, rows, err
	}
	current, found, err := runrecord.ResolveStageReceipt(ctx, reader, stage.Operation, stage.Node)
	if err != nil || !found || current.ID != id {
		return s, rows, errors.Join(err, errors.New("evaluation: stale capture stage"))
	}
	rows, err = s.completed(ctx, reader, stage, stage.Operation, seq, fit)
	return s, rows, err
}
