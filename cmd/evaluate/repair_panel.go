package main

import (
	"bytes"
	"cmp"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"reflect"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
)

// The panel is every repair of the first wave the judge can score, frozen before the search spends a card hour on
// it. The fresh freeze refused 13 of the 37 ranks it looked at before any model ran (SQA-985), so the wave's 92
// tasks are not the search's denominator: the scorable ones are, and they are counted here with what each has
// already been shown to a worker. No model runs, and the judge's source is the qualified worker's and is not changed:
// its limits decide what is refused.
const (
	panelRule = "wave 1, every rank in order; the 24 fresh repairs and the 13 ranks their freeze refused stand as frozen; a spent rank keeps the neighbor its attempts ran with, and any other rank takes the fresh freeze's neighbor rule; a rank outside the fresh freeze is scorable where its base fails each check by assertion and its known repair passes the checks and the neighbor in the sandbox inside one budget, and is refused under its class otherwise"
	// panelHints is what a worker is shown beyond the task. The qualified worker's source appends the terms of the
	// base's failing assertion that its assigned source also holds (repairHints), and an attempt that left them out
	// would be another worker's. The terms read nothing from the known repair. The source they are found in does: an
	// attempt is assigned the production files its known repair changes, so the wave measures fixing inside a given
	// file set and not finding it (SQA-987).
	panelHints = "the terms of the base's failing assertion found in the assigned source, as the qualified worker's source appends them; the assigned source is the production files the known repair changes, so the wave is scoped by its answers"

	exposureSpent    = "spent"
	exposureStageOne = "fresh stage one"
	exposureStageTwo = "fresh stage two"
	exposureUnseen   = "unseen"
)

// panelExposures are what a rank has been shown to a worker, in the order the counts are reported: both spent sets
// ran on several worker policies, the qualified worker ran once on fresh stage one, and nothing has read a repair of
// fresh stage two or an unseen rank.
var panelExposures = []string{exposureSpent, exposureStageOne, exposureStageTwo, exposureUnseen}

// panelRefusals are the classes a refusal is counted under, each by what the control said.
var panelRefusals = []struct{ class, said string }{
	{"a check the judge cannot read", "unsupported repair oracle"},
	{"a new directory", "adds a file where the base has no directory"},
	{"a deleted file", "the known repair deletes"},
	{"over the budget", "the known repair takes the judge"},
	{"a known repair that fails in the sandbox", "the known repair "},
	{"no neighbor", "no neighbor passes"},
	{"no scope the judge assigns", "repair file"},
	{"no scope the judge assigns", "empty repair scope"},
	{"no scope the judge assigns", "names no assertion check"},
	{"a base that does not fail by assertion", "missing undo assertion"},
	{"a base that does not fail by assertion", "test process exited"},
	// The judge reports a base's check that ended without a failing assertion by the check's own command line, and a
	// long one is cut before its ending.
	{"a base that does not fail by assertion", "go test "},
}

//go:embed repair_panel.json
var panelFrozen []byte

// panelRepair is one rank of the wave: a scorable repair with the control that admitted it, or a refused one with
// its class and what the control said.
type panelRepair struct {
	Rank     int
	Exposure string
	Case     *presenceCase `json:",omitempty"`
	Undo     []string      `json:",omitempty"`
	Streams  []string      `json:",omitempty"`
	Judge    time.Duration `json:",omitzero"`
	Refused  string        `json:",omitempty"`
	Why      string        `json:",omitempty"`
}

type panelDocument struct {
	Panel, Rule  string
	Wave         int
	Budget       time.Duration `json:",omitzero"`
	Shows, Hints string        `json:",omitempty"`
	// First is the kept pass a sealed wave carries its ranks from.
	First   artifact.ID   `json:",omitzero"`
	Repairs []panelRepair `json:",omitempty"`
}

// refuse files what a control said of a rank under its class.
func (r *panelRepair) refuse(why string) {
	r.Refused, r.Why = "another refusal", why
	for _, refusal := range panelRefusals {
		if strings.Contains(why, refusal.said) {
			r.Refused = refusal.class
			return
		}
	}
}

// panelSpent maps each spent rank to its place in its set: the pinned set first, then the rule's.
func panelSpent() map[int]int {
	spent := map[int]int{}
	for i, pin := range presencePins {
		spent[pin.Rank], spent[(2*i+1)*92/24] = i, len(presencePins)+i
	}
	return spent
}

// frozenPanel reads the frozen panel and holds it to its rule and to the fresh freeze it stands on.
func frozenPanel() (panelDocument, error) {
	var d panelDocument
	decoder := json.NewDecoder(bytes.NewReader(panelFrozen))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&d); err != nil {
		return d, err
	}
	if d.Panel != presencePanel || d.Rule != panelRule || d.Wave != 1 || d.Shows != showTests || d.Hints != panelHints {
		return d, errors.New("the panel was frozen under another rule or level")
	}
	if len(d.Repairs) == 0 {
		return d, nil
	}
	fresh, err := frozenRepairs()
	if err != nil {
		return d, err
	}
	exposure, spent := map[int]string{}, panelSpent()
	for rank := range spent {
		exposure[rank] = exposureSpent
	}
	for _, control := range fresh.Cases {
		exposure[control.Rank] = panelExposures[control.Stage]
	}
	for i, r := range d.Repairs {
		want := cmp.Or(exposure[r.Rank], exposureUnseen)
		filed := panelRepair{}
		if r.Why != "" {
			filed.refuse(r.Why)
		}
		if r.Rank != i || r.Exposure != want || (r.Case == nil) == (r.Refused == "") || r.Refused != filed.Refused {
			return d, fmt.Errorf("rank %d of the panel is out of place, mislabelled or neither scorable nor refused under its class", i)
		}
		if c := r.Case; c != nil && (c.Base == "" || c.Neighbor == "" || len(c.Checks) == 0 || len(c.Paths) == 0 || len(r.Undo) != len(c.Checks) ||
			len(r.Streams) == 0 || r.Judge <= 0 || r.Judge >= d.Budget) {
			return d, fmt.Errorf("rank %d of the panel is scorable without its control", i)
		}
	}
	for _, control := range fresh.Cases {
		r := d.Repairs[min(control.Rank, len(d.Repairs)-1)]
		if r.Case == nil || !reflect.DeepEqual(*r.Case, control.Case) || !slices.Equal(r.Undo, control.Undo) || !slices.Equal(r.Streams, control.Streams) || r.Judge != control.Judge {
			return d, fmt.Errorf("rank %d of the panel is not the fresh repair frozen there", control.Rank)
		}
	}
	for _, refusal := range fresh.Refused {
		if r := d.Repairs[min(refusal.Rank, len(d.Repairs)-1)]; r.Case != nil || r.Why != refusal.Why {
			return d, fmt.Errorf("rank %d of the panel is not the refusal the fresh freeze made there", refusal.Rank)
		}
	}
	if d.Budget != fresh.Budget {
		return d, errors.New("the panel was frozen at another budget than the fresh repairs")
	}
	return d, nil
}

// counts tallies the panel by exposure: the scorable repairs, and the refused ones by class.
func (d panelDocument) counts() (scorable map[string]int, refused map[string]map[string]int) {
	scorable, refused = map[string]int{}, map[string]map[string]int{}
	for _, r := range d.Repairs {
		if r.Case != nil {
			scorable[r.Exposure]++
			continue
		}
		if refused[r.Exposure] == nil {
			refused[r.Exposure] = map[string]int{}
		}
		refused[r.Exposure][r.Refused]++
	}
	return scorable, refused
}

// freezePanel reads every rank of the first wave by the rule and prints the frozen document. It refuses once the
// panel is frozen: the denominator is set once, before the search.
func freezePanel(ctx context.Context, budget time.Duration) (err error) {
	d, err := frozenPanel()
	if err != nil {
		return err
	}
	fresh, err := frozenRepairs()
	if err != nil {
		return err
	}
	if len(d.Repairs) > 0 || budget != fresh.Budget {
		return fmt.Errorf("the panel is frozen once, at the fresh repairs' %v a task", fresh.Budget)
	}
	d.Budget = budget
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	tasks, admitted, err := repairWave(ctx, db)
	if err != nil {
		return err
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	// The spent sets' cases are the ones their attempts ran on, each with the neighbor it was judged against.
	pinned, err := presenceCases(ctx, db, root, nil)
	if err != nil {
		return err
	}
	original, err := originalReading(roots)
	if err != nil {
		return err
	}
	ruled, err := presenceCases(ctx, db, root, original.Cases)
	if err != nil {
		return err
	}
	ran, spent := append(pinned, ruled...), panelSpent()
	scratch, cache, modules, err := repairBench(ctx, root, "panel-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return err
	}
	frozen, refusals := map[int]freshControl{}, map[int]string{}
	for _, control := range fresh.Cases {
		frozen[control.Rank] = control
	}
	for _, refusal := range fresh.Refused {
		refusals[refusal.Rank] = refusal.Why
	}
	for rank, task := range tasks {
		if task.Wave != d.Wave {
			continue
		}
		r := panelRepair{Rank: rank, Exposure: exposureUnseen}
		place, wasSpent := spent[rank]
		control, wasFrozen := frozen[rank]
		why, wasRefused := refusals[rank]
		switch {
		case wasFrozen:
			r.Exposure = panelExposures[control.Stage]
		case wasRefused:
			r.refuse(why)
		default:
			fmt.Fprintf(os.Stderr, "known repair at rank %d\n", rank)
			c, refusal := ran[min(place, len(ran)-1)], error(nil)
			if wasSpent {
				r.Exposure = exposureSpent
			} else {
				c, refusal = freshCase(ctx, root, task, admitted[rank], d.Wave)
			}
			if refusal == nil {
				control, refusal = c.control(ctx, root, scratch, cache, modules, budget)
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			if refusal != nil {
				why, _, _ := strings.Cut(refusal.Error(), "\n")
				if errors.Is(refusal, fs.ErrNotExist) {
					// The judge writes a patch's files into directories the base holds, and makes none.
					why = "the known repair adds a file where the base has no directory"
				}
				r.refuse(why[:min(len(why), 240)])
				fmt.Fprintf(os.Stderr, "rank %d refused: %s\n", rank, r.Refused)
			}
		}
		if r.Refused == "" {
			r.Case, r.Undo, r.Streams, r.Judge = &control.Case, control.Undo, control.Streams, control.Judge
		}
		d.Repairs = append(d.Repairs, r)
	}
	scorable, refused := d.counts()
	for _, exposure := range panelExposures {
		fmt.Fprintf(os.Stderr, "%s: %d scorable, refused %v\n", exposure, scorable[exposure], refused[exposure])
	}
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(d)
}
