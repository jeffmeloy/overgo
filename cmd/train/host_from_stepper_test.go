package main

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"strings"
	"testing"

	"overgo/internal/optimizer"
	"overgo/internal/testcheck"
)

// TestTabularAndSeriesRoutesRecordTheStepperThatRan verifies that the tabular
// and seriesforecast objective routes derive HeldoutRun.Host from the trainer's
// optimizer stepper state rather than runtime.GOOS, and confirms the host
// optimizer snapshot carries F64 momentum with empty F32 momentum.
func TestTabularAndSeriesRoutesRecordTheStepperThatRan(t *testing.T) {
	t.Parallel()
	// Confirm the host optimizer's snapshot contract used to distinguish host
	// from CUDA device steppers.
	weights := make([]float32, 4)
	grads := make([]float32, 4)
	optPlan := testcheck.Must(optimizer.CompilePlan(4, []optimizer.GroupSpec{{Name: "g", Start: 0, End: 4, Rows: 4, Cols: 1}}))(t)
	hostOpt := testcheck.Must(optimizer.New(weights, grads, optPlan, optimizer.Config{BaseLearningRate: 0.01, Momentum: 0.9, Steps: 1}))(t)
	if len(hostOpt.Snapshot().MomentumF32) != 0 {
		t.Fatalf("host optimizer snapshot unexpectedly carried F32 momentum (%d entries)", len(hostOpt.Snapshot().MomentumF32))
	}

	fset := token.NewFileSet()
	for _, filename := range []string{"route_tabular.go", "route_seriesforecast_objective.go"} {
		file := testcheck.Must(parser.ParseFile(fset, filename, nil, 0))(t)
		for _, imp := range file.Imports {
			if imp.Path.Value == `"runtime"` {
				t.Errorf("%s imports runtime; Host must be read from the stepper that ran, not runtime.GOOS", filename)
			}
		}
		foundHost := false
		ast.Inspect(file, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				if ident, ok := sel.X.(*ast.Ident); ok && ident.Name == "runtime" && sel.Sel.Name == "GOOS" {
					t.Errorf("%s references runtime.GOOS; Host must be read from the stepper that ran", filename)
				}
			}
			lit, ok := n.(*ast.CompositeLit)
			if !ok {
				return true
			}
			sel, ok := lit.Type.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "HeldoutRun" {
				return true
			}
			for _, elt := range lit.Elts {
				kv, ok := elt.(*ast.KeyValueExpr)
				if !ok {
					continue
				}
				key, ok := kv.Key.(*ast.Ident)
				if !ok || key.Name != "Host" {
					continue
				}
				foundHost = true
				var buf bytes.Buffer
				testcheck.NoError(t, printer.Fprint(&buf, fset, kv.Value))
				expr := buf.String()
				if strings.Contains(expr, "GOOS") {
					t.Errorf("%s sets HeldoutRun.Host from GOOS (%s)", filename, expr)
				}
				if !strings.Contains(expr, "trainer.Snapshot()") {
					t.Errorf("%s sets HeldoutRun.Host to %q, want it derived from trainer.Snapshot()", filename, expr)
				}
			}
			return true
		})
		if !foundHost {
			t.Errorf("%s contains no HeldoutRun.Host field assignment", filename)
		}
	}
}
