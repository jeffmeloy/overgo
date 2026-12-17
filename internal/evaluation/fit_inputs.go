package evaluation

import (
	"context"
	"errors"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/composition"
	"overgo/internal/runrecord"
)

// pilotInputs are the content rows of only the two open roles. Rows
// stay in declaration order for reproducible means and family summaries.
type pilotInputs struct {
	source, target [][]float64
	families       []string
}

func (q QualifiedRelease) splitRows(r pilotRequests, donor, native captureRows) (fit, dev pilotInputs, err error) {
	read := func(data []byte, width, position int) []float64 {
		row := make([]float64, width)
		at := position * width * binaryschema.Uint32Bytes
		for i := range row {
			row[i] = float64(binaryschema.LittleEndian.Float32(data[at:]))
			at += binaryschema.Uint32Bytes
		}
		return row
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
			if family == "" || len(pair.Pairs) != len(pair.Content) || len(pair.Excluded) != 0 {
				return fit, dev, errors.New("evaluation: missing or foreign fit case")
			}
			delete(families, pair.Case)
			for i, indices := range pair.Pairs {
				if !pair.Content[i] {
					continue
				}
				if indices[0] < 0 || indices[0] >= len(pair.Donor.IDs) || indices[1] < 0 || indices[1] >= len(pair.Native.IDs) {
					return fit, dev, errors.New("evaluation: position outside captured sequence")
				}
				x, y := read(donor.Matrices[at], q.donorWidth, indices[0]), read(native.Matrices[at], q.nativeWidth, indices[1])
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
