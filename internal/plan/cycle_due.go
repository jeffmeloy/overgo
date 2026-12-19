package plan

// DueCell is one thing the newest published scorecard no longer covers of what a cycle measures: a cell a cycle's cells
// phase would measure now, by the name its scorecard row shows and its validation, with why; or, with no cell named, a
// finding about what the publication covers as a whole. As a due test it is a lane's test whose last result no longer
// says what the test does, by its package and name.
type DueCell struct {
	Cell string `json:"cell,omitempty"`
	Why  string `json:"why"`
}

// String is the cell and why it is due.
func (due DueCell) String() string {
	if due.Cell == "" {
		return due.Why
	}
	return due.Cell + ": " + due.Why
}

// CycleDue is what cmd/validate -cycle-due answers and the loop's trigger reads (cmd/loop HandStartDue): the newest
// published scorecard and the commit its cycle measured, none where none is published; the cells it no longer covers,
// by the rule a cells phase chooses its cells by and a publication's check holds it to (cmd/validate uncovered), so a
// cycle is due exactly where its publication would no longer close; and the lanes' tests a re-test would run now, which
// a cycle's lanes phase runs and which start no cycle of their own.
type CycleDue struct {
	Record string    `json:"record,omitempty"`
	Commit string    `json:"commit,omitempty"`
	Cells  []DueCell `json:"cells"`
	Tests  []DueCell `json:"tests"`
}
