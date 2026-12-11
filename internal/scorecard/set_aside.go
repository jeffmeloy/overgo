package scorecard

import (
	"context"
	"errors"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
)

// setAside reports whether a record that takes a serving attempt out of the
// scorecard's reading depends on the artifact. A gate result does, since its
// run measured the attempt, and so does the record of a contended reading.
// Build reads no attempt it sets aside (servingByRecipe), and a comparison
// reads no published reading of one (History).
func setAside(ctx context.Context, store *overgodb.Store, id artifact.ID) (bool, error) {
	children, err := store.Children(ctx, id)
	if err != nil {
		return false, err
	}
	for _, edge := range children {
		if edge.Relation != artifact.RelationDependsOn {
			continue
		}
		child, found, err := store.Artifact(ctx, edge.Child)
		if err != nil {
			return false, err
		}
		if found && (child.Schema == runrecord.GateSchema || child.Schema == contendedSchema) {
			return true, nil
		}
	}
	return false, nil
}

// History is the published records as a comparison of a cell with its earlier readings reads them (Reference,
// Earlier): each serving reading whose attempt the store has set aside (setAside) is taken out of the record that
// holds it, as Build leaves the attempt out of every record it reads after. A record keeps what its cells read when it
// was published, and the store may set an attempt aside after: d0d0199's Qwen3.5-4B peak memory at 4096 and 16384
// tokens, read beside other work and left live by SQA-739, was set aside after its record was published, stood as the
// baseline of two false declines, and would have widened the 4096 tokens' allowance to 571 MB for as long as the cell's
// window held it (set-aside-references). Outside the package only ReadHistory makes one, so no comparison reads a
// published reading the store has not judged.
type History struct{ records []Record }

// ReadHistory is the records, oldest first with the one judged last, as the store at root judges their serving
// readings now (History). The store opens read-only, and only when a record names the attempt a serving reading was
// read from, since an open replays the whole store; one that cannot be opened then is an error, so no reading is
// compared unjudged.
func ReadHistory(ctx context.Context, root string, records []Record) (History, error) {
	if !slices.ContainsFunc(records, func(record Record) bool {
		return slices.ContainsFunc(record.Rows, func(row Row) bool {
			return slices.ContainsFunc(slices.Concat(slices.Collect(maps.Values(row.Cells)), row.Lengths, row.Warm), servingReading)
		})
	}) {
		return History{records: records}, nil
	}
	store, err := overgodb.OpenReadOnly(root)
	if err != nil {
		return History{}, err
	}
	history, err := judgedHistory(ctx, store, records)
	return history, errors.Join(err, store.Close())
}

// servingReading says a cell is a serving reading that names the attempt it was read from, which the store may set aside.
func servingReading(cell Cell) bool {
	return cell.Measured() && cell.Contract.Origin == originServing && cell.Source.Valid()
}

// judgedHistory is the records with each serving reading the store has set aside taken out (History): a row's cell of a
// column becomes a gap that says so, and a cell of a longer prompt or of the warm request is dropped, as one no attempt
// read. Each attempt is judged once, however many records carry its reading.
func judgedHistory(ctx context.Context, store *overgodb.Store, records []Record) (History, error) {
	judged := map[artifact.ID]bool{}
	aside := func(cell Cell) (bool, error) {
		if !servingReading(cell) {
			return false, nil
		}
		if out, read := judged[cell.Source]; read {
			return out, nil
		}
		out, err := setAside(ctx, store, cell.Source)
		judged[cell.Source] = out
		return out, err
	}
	history := History{records: slices.Clone(records)}
	for index := range history.records {
		record := &history.records[index]
		record.Rows = slices.Clone(record.Rows)
		for at := range record.Rows {
			row, err := record.Rows[at].withoutAside(aside)
			if err != nil {
				return History{}, err
			}
			record.Rows[at] = row
		}
	}
	return history, nil
}

// withoutAside is the row with each reading aside says the store has set aside taken out (judgedHistory).
func (row Row) withoutAside(aside func(Cell) (bool, error)) (Row, error) {
	cells := maps.Clone(row.Cells)
	for column, cell := range row.Cells {
		out, err := aside(cell)
		if err != nil {
			return row, err
		}
		if out {
			cells[column] = gap("set aside since it was published: a gate's result or a record of a contended reading depends on " + cell.Source.String() + ", the attempt it was read from")
		}
	}
	row.Cells = cells
	for _, listed := range []*[]Cell{&row.Lengths, &row.Warm} {
		var kept []Cell
		for _, cell := range *listed {
			out, err := aside(cell)
			if err != nil {
				return row, err
			}
			if !out {
				kept = append(kept, cell)
			}
		}
		*listed = kept
	}
	return row, nil
}
