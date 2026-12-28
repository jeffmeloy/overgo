package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/auditsupply"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
)

type auditReport struct {
	Record   string                `json:"scorecard"`
	Registry artifact.ID           `json:"registry"`
	Design   string                `json:"design"`
	Unknown  string                `json:"supply_unknown,omitempty"`
	Supply   auditsupply.Inventory `json:"inventory"`
	Unspent  map[recipe.Task]int   `json:"confirmed_unspent_sealed"`
	Cells    []scorecard.CellPower `json:"cells"`
}

// priorTIFA reconstructs the shared scorecard cohort without selecting a new panel.
func priorTIFA(path string, roots dataroot.Roots) (auditsupply.Sample, error) {
	prior, err := auditsupply.Heldout(path, roots, 64, 17)
	if err == nil && prior.Selection.String() != "profile:sha256:5842ea86171de7e3943965e6a8c4eba91cd7ae430b0a17a01c95e82192640457" {
		err = errors.New("evaluate: prior TIFA exposure changed")
	}
	return prior, err
}

// readAuditReport always reads the current handoff and the newest judged
// publication. No previous report or preflight can authorize a later panel.
func readAuditReport(ctx context.Context, roots dataroot.Roots) (r auditReport, err error) {
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return r, err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	history, err := scorecard.ReadHistory(ctx, store, scorecard.Directory(roots.Store))
	if err != nil {
		return r, err
	}
	record, ok := history.Newest()
	if !ok {
		return r, errors.New("evaluate: no published scorecard for audit power")
	}
	r.Record = record.Name
	r.Registry, err = artifact.JSONID(artifact.KindProfile, record.Rows)
	if err != nil {
		return r, err
	}
	sample, err := priorTIFA(roots.Dataset("tifa_v1.0", "tifa_v1.0_question_answers.json"), roots)
	if err == nil {
		r.Supply, err = sample.Inventory(ctx, store)
	}
	if err != nil {
		r.Unknown = err.Error()
		r.Supply = auditsupply.Inventory{}
	}
	r.Unspent = map[recipe.Task]int{}
	for _, row := range record.Rows {
		r.Unspent[row.Task] = 0
	}
	r.Unspent[recipe.TaskImageGen] = r.Supply.MOSS - r.Supply.MOSSExposed
	r.Unspent[recipe.TaskInference] = r.Supply.Text.Families
	r.Design = "One-sided fixed sign test on independent pairs, ties count as nonwins. Quality uses declared families or outputs. Timing and memory shifts assume independent draws from recorded repeat noise. Only MOSS controls and released text have confirmed sealed views. Zero means no confirmed supply. No audit opened."
	r.Cells = record.AuditPower(ctx, store, r.Supply.Families)
	return r, ctx.Err()
}

func (o *evaluationTools) audit(ctx context.Context, given clioptions.Overrides) error {
	panel := len(given) == 4 && given.Has("audit-task") && given.Has("audit-effect") && given.Has("cases") && o.auditTask != "" && o.captionCases > 0
	if !o.auditPower || flag.NArg() != 0 || len(given) != 1 && !panel {
		return errors.New("usage: evaluate -audit-power [-audit-task <task> -cases N -audit-effect <target win probability above 0.5>]")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	r, err := readAuditReport(ctx, roots)
	if err != nil {
		return err
	}
	if o.auditTask != "" {
		return evaluation.SignPower(o.captionCases).Check(os.Stdout, "sealed "+o.auditTask, r.Unspent[recipe.Task(o.auditTask)], o.auditEffect)
	}
	// Publish only complete inventories. A repeat of the same publication
	// and family exposures resolves to the same evidence.
	if r.Unknown == "" {
		content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.audit-power.v1"}, r)
		if err != nil {
			return err
		}
		db, err := overgodb.OpenContext(ctx, roots.Store)
		if err != nil {
			return err
		}
		_, err = artifact.Publish(ctx, db, artifact.Batch{Key: "audit-power/" + content.Descriptor.ID.String(), Contents: []artifact.Content{content}})
		if err = errors.Join(err, db.Close()); err != nil {
			return err
		}
		fmt.Fprintln(os.Stderr, "audit inventory", content.Descriptor.ID)
	}
	if err := json.NewEncoder(os.Stdout).Encode(r); err != nil {
		return err
	}
	if r.Unknown != "" {
		return errors.New("evaluate: supply unknown: " + r.Unknown)
	}
	return nil
}
