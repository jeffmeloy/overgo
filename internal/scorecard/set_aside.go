package scorecard

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

// openClaims are the restoration claims open in a store, each under the alias of the cell and commit it claims
// (runrecord.RestorationClaimAlias), read once for a reading of many serving attempts: while none is open no attempt is
// claimed, so judging an attempt decodes no record of its own to ask (setAside), and while one is, each attempt's cell is
// looked up rather than resolved. A history decoded every serving attempt its records name, about three quarters of
// what judging them cost, to ask a question no open claim could answer yes.
type openClaims map[string]runrecord.RestorationClaim

// readOpenClaims reads the restoration claims open in store (openClaims).
func readOpenClaims(ctx context.Context, store *overgodb.Store) (openClaims, error) {
	listed, err := runrecord.OpenRestorationClaims(ctx, store)
	if err != nil {
		return nil, err
	}
	claims := make(openClaims, len(listed))
	for _, claim := range listed {
		claims[runrecord.RestorationClaimAlias(claim.Model, claim.Recipe, claim.Commit)] = claim
	}
	return claims, nil
}

// setAside reports whether a record that takes a serving attempt out of the
// scorecard's reading depends on the artifact. A gate result does, since its
// run measured the attempt, and so do the record of a contended reading and a
// restoration control's (runrecord.PublishRestorationRecord), whose trials ran
// under a protocol of their own; and an attempt a restoration trial's open claim
// holds is set aside too (claimed), from the moment it exists.
// Build reads no attempt it sets aside (servingByRecipe), and a comparison
// reads no published reading of one (History).
func (claims openClaims) setAside(ctx context.Context, store *overgodb.Store, id artifact.ID) (bool, error) {
	if aside, err := recordedAside(ctx, store, id); err != nil || aside || len(claims) == 0 {
		return aside, err
	}
	return claims.claimed(ctx, store, id)
}

// recordedAside reports whether a record that takes the serving attempt out of the scorecard's reading depends on it
// (setAside, but for a claim).
func recordedAside(ctx context.Context, store *overgodb.Store, id artifact.ID) (bool, error) {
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
		if found && (child.Schema == runrecord.GateSchema || child.Schema == contendedSchema || child.Schema == runrecord.RestorationRecordSchema) {
			return true, nil
		}
	}
	return false, nil
}

// claimed says a serving attempt is a restoration trial's whose claim is open (runrecord.RestorationClaim): of the
// claimed cell, by the claimed commit, introduced after the claim. A historical arm publishes its attempts as any run
// does, so its trial claims them before they exist, and none is read live between the attempt and the run's setting it
// aside by name, nor after a run that ended before it could.
func (claims openClaims) claimed(ctx context.Context, store *overgodb.Store, id artifact.ID) (bool, error) {
	descriptor, found, err := store.Artifact(ctx, id)
	if err != nil || !found || descriptor.Schema != runrecord.ServingObservationSchema {
		return false, err
	}
	observation, err := runrecord.RequireServingObservation(ctx, store, id)
	if err != nil {
		return false, err
	}
	introduced, found, err := store.ArtifactIntroduction(ctx, id)
	if err != nil || !found {
		return false, err
	}
	return claims.hold(observation, introduced.Sequence), nil
}

// hold is claimed for an observation read already, which the store introduced at sequence.
func (claims openClaims) hold(observation runrecord.ServingObservation, sequence uint64) bool {
	claim, open := claims[runrecord.RestorationClaimAlias(observation.Model, observation.Recipe, observation.CodeCommit)]
	return open && sequence > claim.After
}

// CloseControlClaim ends a restoration trial's claim: it sets aside, by name, every serving attempt of the claimed cell
// by the claimed commit the store introduced after the claim, as SetAsideControls does, handed off or not, since no
// other measurement of the cell runs beside a trial and a trial that ended early hands off nothing; and then unbinds the
// claim (runrecord.CloseRestorationClaim). It returns how many it set aside. A run closes each trial's claim as the
// trial ends, and a resumed run closes the claim the run it resumes left open.
func CloseControlClaim(ctx context.Context, store *overgodb.Store, claim runrecord.RestorationClaim) (int, error) {
	if err := store.Refresh(ctx); err != nil {
		return 0, err
	}
	var attempts []artifact.ID
	_, err := overgodb.VisitDecodedDocuments(ctx, store, overgodb.DocumentQuery{
		Contracts: []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: runrecord.ServingObservationMediaType, Schema: runrecord.ServingObservationSchema}},
		Order:     overgodb.DocumentNewestFirst,
	}, runrecord.ParseServingObservation, func(view overgodb.DocumentView, observation runrecord.ServingObservation) error {
		if view.Sequence <= claim.After {
			return errClaimRead
		}
		if observation.Model == claim.Model && observation.Recipe == claim.Recipe && observation.CodeCommit == claim.Commit {
			attempts = append(attempts, view.Content.Descriptor.ID)
		}
		return nil
	})
	if err != nil && !errors.Is(err, errClaimRead) {
		return 0, err
	}
	set, err := SetAsideControls(ctx, store, claim.Protocol, attempts)
	if err != nil {
		return set, err
	}
	return set, runrecord.CloseRestorationClaim(ctx, store, claim)
}

// errClaimRead stops CloseControlClaim's read at the first attempt the store introduced before the claim.
var errClaimRead = errors.New("the attempts introduced after the claim are read")

// History is the published records as a comparison of a cell with its earlier readings reads them (Reference,
// Earlier, Moves): each serving reading whose attempt the store has set aside (setAside) is taken out of the record that
// holds it, as Build leaves the attempt out of every record it reads after. A record keeps what its cells read when it
// was published, and the store may set an attempt aside after: d0d0199's Qwen3.5-4B peak memory at 4096 and 16384
// tokens, read beside other work and left live by SQA-739, was set aside after its record was published, stood as the
// baseline of two false declines, and would have widened the 4096 tokens' allowance to 571 MB for as long as the cell's
// window held it (set-aside-references). Outside the package only ReadHistory makes one, and the published records
// reach a caller only through one, so no caller reads or compares a published reading the store has not judged.
// attempt reads a serving attempt's own record, and whether the store holds one, from the store ReadHistory judged
// with, under its context, while its caller holds the store open, so a restoration reads the page-cache start the
// attempts it was read from state (recordedStart); a history that holds none, as OpenHistory's, whose store it closes,
// takes the starts its cells name. quality judges a held-out quality's decline by the cases its two readings answered,
// as a filed one is judged (Supported), in that store while it is open; a history that holds none judges by values.
type History struct {
	records []Record
	attempt func(artifact.ID) (runrecord.ServingObservation, bool, error)
	quality func(Comparison) (bool, string)
	// replaced is what each key's matched control says beside the history (WithReplacements), none where nothing does;
	// accepted is the answered acceptance of each key one holds, by which the cell each judgment reads is held
	// (unreplaced).
	replaced map[string]ReplacementOutcome
	accepted map[string]Replacement
	// live is the rows a store reads now and nothing has published, in the newest record's place for what the history
	// says of its restorations (Live), none where the newest record's are.
	live []Row
}

// ReadHistory is the records published in directory, oldest first, as the store judges their serving readings now
// (History). It judges with the store its caller holds, refreshed first, and opens none: the web UI's history reads the
// store its server holds, so a page opens and replays no store (SQA-764), and a caller that holds none opens it once.
func ReadHistory(ctx context.Context, store *overgodb.Store, directory string) (History, error) {
	published, err := readRecords(directory)
	if err != nil {
		return History{}, err
	}
	if err := store.Refresh(ctx); err != nil {
		return History{}, err
	}
	history, err := judgedHistory(ctx, store, published)
	history.attempt = func(id artifact.ID) (runrecord.ServingObservation, bool, error) {
		descriptor, found, err := store.Artifact(ctx, id)
		if err != nil || !found || descriptor.Schema != runrecord.ServingObservationSchema {
			return runrecord.ServingObservation{}, false, err
		}
		observation, err := runrecord.RequireServingObservation(ctx, store, id)
		return observation, true, err
	}
	history.quality = func(declined Comparison) (bool, string) { return judgeQuality(ctx, store, nil, declined) }
	return history, err
}

// OpenHistory is the records published beside the store at storeRoot (Directory) as the store judges them now
// (ReadHistory), for a caller that holds no open store: it opens the store read-only once for the read. The records
// are those of the store it opens, so no caller judges one store's records with another. The loop's cycle and
// validate's reach had each opened the store for it, two openers of one judgement; a cell whose only reading the store
// set aside after its record was published is read by no record, so a run measures it again (SQA-764).
func OpenHistory(ctx context.Context, storeRoot string) (History, error) {
	store, err := overgodb.OpenReadOnly(storeRoot)
	if err != nil {
		return History{}, err
	}
	history, err := ReadHistory(ctx, store, Directory(storeRoot))
	// The store closes here, so the history reads no attempt's record nor case after (History.attempt, History.quality).
	history.attempt, history.quality = nil, nil
	return history, errors.Join(err, store.Close())
}

// Then is the history with current as its newest record: a record built from the store now (Build), which reads no
// attempt the store has set aside, and not yet published, or an empty one, beside which every published record is
// earlier.
func (history History) Then(current Record) History {
	return History{records: append(slices.Clip(history.records), current), attempt: history.attempt, quality: history.quality}
}

// Through is the history as it stood when the record named was published: that record and those published before it,
// it the newest; false where no record is so named.
func (history History) Through(name string) (History, bool) {
	at := slices.IndexFunc(history.records, func(record Record) bool { return record.Name == name })
	return History{records: slices.Clip(history.records[:at+1]), attempt: history.attempt, quality: history.quality}, at >= 0
}

// Live is the history judging rows, the cells a store reads now and nothing has published, in its newest record's
// place for what it says of its restorations (Restorations), as a decline's -gap judges them: the readings that set each
// target stay its records' own (restorationSources), where Then would make rows a record, and a reading of a target a
// plan set by hand among them. A gap had been judged by the replacements its newest publication decided, so a key that
// publication held read closed while the store read it regressed (SQA-854).
func (history History) Live(rows []Row) History {
	history.live = append([]Row{}, rows...)
	return history
}

// Newest is the history's newest record, false where it holds none.
func (history History) Newest() (Record, bool) {
	if len(history.records) == 0 {
		return Record{}, false
	}
	return history.records[len(history.records)-1], true
}

// Records are the history's records, oldest first, each as the store judged it.
func (history History) Records() []Record {
	return slices.Clone(history.records)
}

// servingReading says a cell is a serving reading that names the attempt it was read from, which the store may set aside.
func servingReading(cell Cell) bool {
	return cell.Measured() && cell.Contract.Origin == originServing && cell.Source.Valid()
}

// unnamedMedian says a serving reading is the median of attempts its record does not name: published before cells named
// every attempt they read (Cell.RepeatSources), with a spread, so read from more than one. The store may since have set
// aside any of them but the one it names (Source), and its attempts are not named, so the store cannot judge them: it is
// no reference, setting no allowance (readingsOf) and judging no later cell (holds). Such a reading with no spread read
// one attempt, its Source, which a history judges (judgedHistory), and stays a reference.
func (c Cell) unnamedMedian() bool {
	return servingReading(c) && len(c.RepeatSources) == 0 && c.Spread > 0
}

// judgedHistory is the records with each serving attempt the store has set aside taken out (History). A cell that names
// its attempts (Cell.RepeatSources) loses each set-aside one from its repeats and is read again from those of its run
// that survive (fromRun), as Build reads it; one whose run's attempts are all set aside, or one of an older record
// that names only its Source when that is set aside, is no reading: a row's cell of a column becomes a gap that says
// so, and a cell of a longer prompt or of the warm request is dropped, as one no attempt read. Each attempt is judged
// once, however many records carry it.
func judgedHistory(ctx context.Context, store *overgodb.Store, records []Record) (History, error) {
	claims, err := readOpenClaims(ctx, store)
	if err != nil {
		return History{}, err
	}
	judged := map[artifact.ID]bool{}
	aside := func(attempt artifact.ID) (bool, error) {
		if out, read := judged[attempt]; read {
			return out, nil
		}
		out, err := claims.setAside(ctx, store, attempt)
		judged[attempt] = out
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

// withoutAside is the row with each attempt aside says the store has set aside taken out of its cells (judgedHistory).
func (row Row) withoutAside(aside func(artifact.ID) (bool, error)) (Row, error) {
	cells := maps.Clone(row.Cells)
	for column, cell := range row.Cells {
		judged, err := cell.withoutAside(column, aside)
		if err != nil {
			return row, err
		}
		cells[column] = judged
	}
	row.Cells = cells
	for _, listed := range []struct {
		cells  *[]Cell
		column func(Cell) metric.Name
	}{{&row.Lengths, lengthColumn}, {&row.Warm, warmColumn}, {&row.HostPeaks, func(Cell) metric.Name { return metric.PeakHostMemory }}} {
		var kept []Cell
		for _, cell := range *listed.cells {
			judged, err := cell.withoutAside(listed.column(cell), aside)
			if err != nil {
				return row, err
			}
			if judged.Measured() || !cell.Measured() {
				kept = append(kept, judged)
			}
		}
		*listed.cells = kept
	}
	return row, nil
}

// withoutAside is a cell of column with each attempt aside says the store has set aside taken out (judgedHistory): read
// again from the attempts of its run that survive where it names them, a gap where none does, and, of an older record's
// cell that names only its Source, a gap where that is set aside.
func (c Cell) withoutAside(column metric.Name, aside func(artifact.ID) (bool, error)) (Cell, error) {
	if !servingReading(c) {
		return c, nil
	}
	if len(c.RepeatSources) == 0 {
		out, err := aside(c.Source)
		if err != nil || !out {
			return c, err
		}
		return gap("set aside since it was published: a gate's result or a record of a contended reading depends on " + c.Source.String() + ", the attempt it was read from"), nil
	}
	if len(c.PeaksWithoutFillingExperts) != 0 && len(c.PeaksWithoutFillingExperts) != len(c.Repeats) {
		return c, fmt.Errorf("the serving peak from %s has %d working peaks for %d repeats", c.Source, len(c.PeaksWithoutFillingExperts), len(c.Repeats))
	}
	if len(c.RepeatSources) != len(c.Repeats) || c.RunRepeats > len(c.Repeats) {
		return c, fmt.Errorf("the serving reading from %s names %d attempts for %d repeats, %d of them its run's", c.Source, len(c.RepeatSources), len(c.Repeats), c.RunRepeats)
	}
	judged := c
	judged.Repeats, judged.RepeatSources, judged.RunRepeats = nil, nil, 0
	judged.PeaksWithoutFillingExperts = nil
	for index, attempt := range c.RepeatSources {
		out, err := aside(attempt)
		if err != nil {
			return c, err
		}
		if out {
			continue
		}
		judged.Repeats, judged.RepeatSources = append(judged.Repeats, c.Repeats[index]), append(judged.RepeatSources, attempt)
		if len(c.PeaksWithoutFillingExperts) > 0 {
			judged.PeaksWithoutFillingExperts = append(judged.PeaksWithoutFillingExperts, c.PeaksWithoutFillingExperts[index])
		}
		if index < c.RunRepeats {
			judged.RunRepeats++
		}
	}
	if len(judged.RepeatSources) == len(c.RepeatSources) {
		return c, nil
	}
	return judged.fromRun(readingOf(column)), nil
}
