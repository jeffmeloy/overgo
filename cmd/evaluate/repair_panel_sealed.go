package main

import (
	"bytes"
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

// The second wave is what retrieval is judged on, so nothing that tunes a worker may read it. Its scorable supply
// still has to be known before three card arms are spent on it: the first wave lost a fifth of its ranks to the
// judge's limits. So the same control runs over every rank, host only, the document it makes is kept in the store
// under its receipt, and the repository keeps the receipt and the counts alone. No repair, test or neighbor of the
// wave is written where a worker's developer reads.
const sealedRule = "wave 2, every rank in order, each under the fresh freeze's neighbor rule; a rank is scorable where its base fails each check by assertion and its known repair passes the checks and the neighbor in the sandbox inside one budget, and is refused under its class otherwise; a refusal that a run in the sandbox made, and not the repair's own files or check text, is run again and must repeat; the document is kept in the store and the repository keeps its receipt and its counts"

const exposureSealed = "sealed"

// waveEvidence is a wave's panel document in the store: every rank with its case and control, or its refusal.
var waveEvidence = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-panel-wave/v1"}

//go:embed repair_panel_sealed.json
var sealHeld []byte

// panelSeal is what the repository keeps of a sealed wave: the receipt of its document, how many of its refusals
// were run again, and the counts.
type panelSeal struct {
	Panel, Rule string
	Wave        int
	Budget      time.Duration  `json:",omitzero"`
	Document    artifact.ID    `json:",omitzero"`
	Repeated    int            `json:",omitempty"`
	Scorable    int            `json:",omitempty"`
	Refused     map[string]int `json:",omitempty"`
}

// heldSeal reads the kept seal and holds it to its rule.
func heldSeal() (panelSeal, error) {
	var seal panelSeal
	decoder := json.NewDecoder(bytes.NewReader(sealHeld))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&seal); err != nil {
		return seal, err
	}
	if seal.Panel != presencePanel || seal.Rule != sealedRule || seal.Wave != 2 {
		return seal, errors.New("the second wave was sealed under another panel or rule")
	}
	return seal, nil
}

// sealedRepeats are the refusals a run in the sandbox made: a slow or failing run could make one of a repair the
// judge can score, so each is run again before the wave is sealed. Every other class is read off the repair's own
// files or its check's text, and a second reading of those says the same.
var sealedRepeats = []string{"a known repair that fails in the sandbox", "over the budget", "no neighbor", "a base that does not fail by assertion", "another refusal"}

// repeats says whether a second reading of a rank made the same of it: its case, neighbor, undo assertion and
// refusal. The streams and the judge's time are each reading's own.
func (r panelRepair) repeats(o panelRepair) bool {
	r.Streams, r.Judge, o.Streams, o.Judge = nil, 0, nil, 0
	return reflect.DeepEqual(r, o)
}

// keepEvidence commits one document under an alias that held previous, as a dependent of parent.
func keepEvidence(ctx context.Context, path, key string, record artifact.Content, alias string, previous, parent artifact.ID) error {
	writer, err := overgodb.OpenContext(ctx, path)
	if err != nil {
		return err
	}
	id := record.Descriptor.ID
	_, err = artifact.CommitBatch(ctx, writer, artifact.Batch{Key: key + id.String(), Contents: []artifact.Content{record}, Aliases: []artifact.AliasBinding{artifact.AliasMove(alias, id, previous)}, Lineage: artifact.DependencyLineage(id, parent)})
	return errors.Join(err, writer.Close())
}

// sealPanel runs the control over every rank of the second wave and keeps what it made. Run again, it reads the kept
// pass, runs once more each refusal a sandbox run made, and seals the wave where each repeats: it keeps the sealed
// document and prints the seal the repository keeps. It refuses once the wave is sealed.
func sealPanel(ctx context.Context, budget time.Duration) (err error) {
	seal, err := heldSeal()
	if err != nil {
		return err
	}
	fresh, err := frozenRepairs()
	if err != nil {
		return err
	}
	if seal.Document != (artifact.ID{}) || budget != fresh.Budget {
		return fmt.Errorf("the second wave is sealed once, at the fresh repairs' %v a task", fresh.Budget)
	}
	d := panelDocument{Panel: presencePanel, Rule: sealedRule, Wave: seal.Wave, Budget: budget}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	parent, err := artifact.ParseID(presencePanel)
	if err != nil {
		return err
	}
	alias := fmt.Sprintf("evaluation.repair-panel.%s.wave%d", parent.DigestHex()[:12], d.Wave)
	first, kept, err := db.ResolveAlias(ctx, alias+".first")
	if err != nil {
		return err
	}
	var prior panelDocument
	if kept {
		// This wave's pass was kept before a wave document had a schema of its own, under the archive's.
		if prior, err = artifact.RequireJSON[panelDocument](ctx, db, repairEvidence, first); err != nil {
			return err
		}
		d.First = first
		if prior.Panel != d.Panel || prior.Wave != d.Wave || prior.Budget != d.Budget {
			return errors.New("the kept pass read another panel, wave or budget")
		}
	}
	tasks, admitted, err := repairWave(ctx, db)
	if err != nil {
		return err
	}
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	scratch, cache, modules, err := repairBench(ctx, root, "sealed-")
	defer os.RemoveAll(scratch)
	if err != nil {
		return err
	}
	var changed []int
	for at, task := range tasks {
		if task.Wave != d.Wave {
			continue
		}
		r := panelRepair{Rank: len(d.Repairs), Exposure: exposureSealed}
		if kept {
			if r.Rank >= len(prior.Repairs) {
				return errors.New("the kept pass read fewer ranks than the wave holds")
			}
			if was := prior.Repairs[r.Rank]; was.Case != nil || !slices.Contains(sealedRepeats, was.Refused) {
				d.Repairs = append(d.Repairs, was)
				continue
			}
			seal.Repeated++
		}
		fmt.Fprintf(os.Stderr, "known repair at rank %d\n", r.Rank)
		c, refusal := freshCase(ctx, root, task, admitted[at], d.Wave)
		var control freshControl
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
			fmt.Fprintf(os.Stderr, "rank %d refused: %s\n", r.Rank, r.Refused)
		} else {
			r.Case, r.Undo, r.Streams, r.Judge = &control.Case, control.Undo, control.Streams, control.Judge
		}
		if kept && !r.repeats(prior.Repairs[r.Rank]) {
			changed = append(changed, r.Rank)
		}
		d.Repairs = append(d.Repairs, r)
	}
	if len(changed) > 0 || kept && len(d.Repairs) != len(prior.Repairs) {
		return fmt.Errorf("run again, ranks %v are not what the kept pass refused", changed)
	}
	record, err := artifact.JSONContent(waveEvidence, d)
	if err != nil {
		return err
	}
	if !kept {
		fmt.Fprintf(os.Stderr, "the pass is kept as %s; running again repeats its sandbox refusals and seals the wave\n", record.Descriptor.ID)
		return keepEvidence(ctx, roots.Store, "evaluation/repair-panel/first/", record, alias+".first", artifact.ID{}, parent)
	}
	previous, _, err := db.ResolveAlias(ctx, alias)
	if err != nil {
		return err
	}
	if err := keepEvidence(ctx, roots.Store, "evaluation/repair-panel/sealed/", record, alias, previous, first); err != nil {
		return err
	}
	scorable, refused := d.counts()
	seal.Budget, seal.Document = d.Budget, record.Descriptor.ID
	seal.Scorable, seal.Refused = scorable[exposureSealed], refused[exposureSealed]
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	return encoder.Encode(seal)
}
