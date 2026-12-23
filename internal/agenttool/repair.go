package agenttool

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/strictjson"
)

// RepairManuals declares the four inspections available to a repair trial.
// A patch is an exact replacement proposal. Only the grader materializes it,
// on a disposable copy. No tool can write a file or grant a human decision.
func RepairManuals() ([]Manual, error) {
	path := Field{Name: "path", Kind: FieldString, Required: true}
	text := func(name string) Field { return Field{Name: name, Kind: FieldString, Required: true} }
	manuals := []Manual{
		{Name: "repair.file", Description: "Read source from one allowed path starting at a 1-based line (default 1).", Arguments: []Field{path, {Name: "line", Kind: FieldInteger}}},
		{Name: "repair.symbol", Description: "Find source lines containing symbol in one allowed path.", Arguments: []Field{path, text("symbol")}},
		{Name: "repair.patch", Description: "Propose replacing one unique exact old string with new in path. Use empty old only for an empty file. The judge tests each revision.", Arguments: []Field{path, text("old"), text("new")}},
		{Name: "repair.check", Description: "Read the independent test result of the current proposal, initially the base."},
	}
	for i, m := range manuals {
		target := EffectTargetBinding{Scope: EffectScopeWorkspace, Argument: "path"}
		if len(m.Arguments) == 0 {
			target.Argument, target.Value = "", "assigned-tree"
		}
		m.Effect, m.Ceiling, m.Transport = EffectInspection, EffectCeiling{Targets: []EffectTargetBinding{target}}, Transport{Kind: TransportBuiltin}
		identified, err := NewManual(m)
		if err != nil {
			return nil, err
		}
		manuals[i] = identified
	}
	return manuals, nil
}

// Bind the actual reader implementation alongside the tool schemas.
//
//go:embed repair.go
var repairPolicy string

func RepairPolicy() string { return repairPolicy }

// RegisterRepairBuiltins binds inspection to the judge's in-memory source
// view. No argument is interpreted as a filesystem path or a command.
func RegisterRepairBuiltins(e *Executor, files map[string]string, result func() string, pageBytes func() int) error {
	manuals, err := RepairManuals()
	if err != nil {
		return err
	}
	for _, m := range manuals {
		if err := e.registerBuiltin(m.Name, func(_ context.Context, raw json.RawMessage) (json.RawMessage, error) {
			var q struct {
				Path, Symbol, Old, New string
				Line                   int
			}
			if err := strictjson.DecodeBytes(raw, &q); err != nil {
				return nil, err
			}
			if m.Name == "repair.check" {
				return json.Marshal(result())
			}
			source, ok := files[q.Path]
			if !ok {
				return nil, errors.New("path outside assigned files")
			}
			if m.Name == "repair.patch" {
				switch {
				case q.Old == q.New:
					return nil, errors.New("unchanged replacement")
				case q.Old == "" && source != "":
					return nil, errors.New("empty old requires an empty file")
				case q.Old != "" && !strings.Contains(source, q.Old):
					return nil, errors.New("old not found in current source")
				case q.Old != "" && strings.Count(source, q.Old) > 1:
					return nil, errors.New("ambiguous old, include surrounding code")
				}
				return json.Marshal(struct{ Path, Old, New string }{q.Path, q.Old, q.New})
			}
			var page strings.Builder
			limit := pageBytes()
			n := 0
			for line := range strings.Lines(source) {
				n++
				if n < q.Line || !strings.Contains(line, q.Symbol) {
					continue
				}
				row := fmt.Sprintf("%d %s", n, line)
				if page.Len()+len(row) > limit {
					if page.Len() == 0 {
						return json.Marshal(fmt.Sprintf("Line %d exceeds this page. Request this file separately or narrow the search.", n))
					}
					fmt.Fprintf(&page, "\nContinue with repair.file at line %d.", n)
					break
				}
				page.WriteString(row)
			}
			if page.Len() == 0 {
				if q.Symbol != "" {
					return json.Marshal("No matching lines. Try a shorter identifier or read the file.")
				}
				return json.Marshal("End of file.")
			}
			return json.Marshal(page.String())
		}); err != nil {
			return err
		}
	}
	return nil
}
