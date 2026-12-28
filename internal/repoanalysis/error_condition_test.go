package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"slices"
	"testing"
)

// errorConditionDrops are the lines and expressions of the if statements of a file whose condition drops an error of type error: one
// compared with nil by == anywhere among conditions joined by && and ||, which the branch not taken loses, and one
// asked err != nil && X, where X reads nothing of the error, which an X that turns the error away loses (a partial read
// accepted). An error the statement's else names, or that its function reads after the statement, is not lost: the
// else or what follows answers it. A read is a use of the error's variable that does not only assign it, so an error
// overwritten after the statement is lost as surely as one never read again. info is the file's package's types.
func errorConditionDrops(fset *token.FileSet, file *ast.File, info *types.Info, _ []byte) []string {
	var lines []string
	var functions []ast.Node
	ast.Inspect(file, func(node ast.Node) bool {
		switch typed := node.(type) {
		case nil:
			return true
		case *ast.FuncDecl, *ast.FuncLit:
			functions = append(functions, typed)
		case *ast.IfStmt:
			for _, compared := range droppedErrors(typed.Cond, info) {
				if !answeredAround(typed, enclosingFunction(functions, typed), compared, info) && !returnedResult(functions, typed, compared, info) &&
					!capturedAndRead(functions, typed, compared, info) {
					lines = append(lines, fmt.Sprintf("%d: %s", fset.Position(typed.Pos()).Line, types.ExprString(compared)))
				}
			}
		}
		return true
	})
	return lines
}

// droppedErrors are the errors cond drops on a branch: each compared with nil by ==, and each asked != nil beside a
// condition joined by && that reads nothing of it.
func droppedErrors(cond ast.Expr, info *types.Info) []ast.Expr {
	compared, isBinary := ast.Unparen(cond).(*ast.BinaryExpr)
	if !isBinary {
		return nil
	}
	switch compared.Op {
	case token.LOR:
		return slices.Concat(droppedErrors(compared.X, info), droppedErrors(compared.Y, info))
	case token.LAND:
		// Check a guard against all its siblings, including calls such as
		// errors.Is at the far end of the conjunction.
		var terms, dropped []ast.Expr
		var flatten func(ast.Expr)
		flatten = func(expr ast.Expr) {
			if pair, ok := ast.Unparen(expr).(*ast.BinaryExpr); ok && pair.Op == token.LAND {
				flatten(pair.X)
				flatten(pair.Y)
				return
			}
			terms = append(terms, expr)
		}
		flatten(cond)
		for _, term := range terms {
			if failure, asked := nilCompared(term, token.NEQ, info); asked {
				if !slices.ContainsFunc(terms, func(other ast.Expr) bool {
					return other != term && readsError(other, failure, info, token.NoPos, token.NoPos)
				}) {
					dropped = append(dropped, failure)
				}
			} else {
				dropped = append(dropped, droppedErrors(term, info)...)
			}
		}
		return dropped
	}
	if failure, asked := nilCompared(compared, token.EQL, info); asked {
		return []ast.Expr{failure}
	}
	return nil
}

// nilCompared gives the error of type error that expr compares with nil by op, either side.
func nilCompared(expr ast.Expr, op token.Token, info *types.Info) (ast.Expr, bool) {
	compared, isBinary := ast.Unparen(expr).(*ast.BinaryExpr)
	if !isBinary || compared.Op != op {
		return nil, false
	}
	failure, other := compared.X, compared.Y
	if isNil(failure) {
		failure, other = other, failure
	}
	// A record's error field describes its state, as in joinedErrorDrops.
	if field, ok := ast.Unparen(failure).(*ast.SelectorExpr); ok && info.Selections[field] != nil {
		return nil, false
	}
	typed, known := info.Types[failure]
	return failure, isNil(other) && known && typed.Type != nil && types.Identical(typed.Type, types.Universe.Lookup("error").Type()) && !contextState(failure, info)
}

// contextState recognizes the standard context cancellation queries.
func contextState(failure ast.Expr, info *types.Info) bool {
	call, ok := ast.Unparen(failure).(*ast.CallExpr)
	if !ok {
		return false
	}
	var name *ast.Ident
	switch fn := ast.Unparen(call.Fun).(type) {
	case *ast.Ident:
		name = fn
	case *ast.SelectorExpr:
		name = fn.Sel
	}
	fn, ok := info.Uses[name].(*types.Func)
	return ok && (fn.FullName() == "(context.Context).Err" || fn.FullName() == "context.Cause")
}

// isNil says expr is the identifier nil.
func isNil(expr ast.Expr) bool {
	identifier, isIdent := ast.Unparen(expr).(*ast.Ident)
	return isIdent && identifier.Name == "nil"
}

// errorObject is the variable or field an error expression names, none for a call's result.
func errorObject(failure ast.Expr, info *types.Info) types.Object {
	switch typed := ast.Unparen(failure).(type) {
	case *ast.Ident:
		return info.Uses[typed]
	case *ast.SelectorExpr:
		return info.Uses[typed.Sel]
	}
	return nil
}

// readsError says node reads the error failure is within [from, to), to unbounded where it is no position: a use of
// the variable it names that does not only assign it, or, for an element (errs[i]), the same expression again. A
// call's result is read by nothing.
func readsError(node ast.Node, failure ast.Expr, info *types.Info, from, to token.Pos) bool {
	within := func(at token.Pos) bool { return at >= from && (!to.IsValid() || at < to) }
	if object := errorObject(failure, info); object != nil {
		return reads(node, object, info, within)
	}
	if _, isCall := ast.Unparen(failure).(*ast.CallExpr); isCall {
		return false
	}
	spelled, found := types.ExprString(failure), false
	ast.Inspect(node, func(inner ast.Node) bool {
		expression, isExpression := inner.(ast.Expr)
		found = found || isExpression && within(expression.Pos()) && types.ExprString(expression) == spelled
		return !found
	})
	return found
}

// reads says node holds a use of object at a position within takes that does not only assign it.
func reads(node ast.Node, object types.Object, info *types.Info, within func(token.Pos) bool) bool {
	assigned := map[*ast.Ident]bool{}
	found := false
	ast.Inspect(node, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.AssignStmt:
			for _, target := range typed.Lhs {
				if named := assignedName(target); named != nil {
					assigned[named] = true
				}
			}
		case *ast.Ident:
			found = found || within(typed.Pos()) && !assigned[typed] && info.Uses[typed] == object
		}
		return !found
	})
	return found
}

// assignedName is the identifier an assignment's target names, the field's for a selector, none for another target.
func assignedName(target ast.Expr) *ast.Ident {
	switch typed := ast.Unparen(target).(type) {
	case *ast.Ident:
		return typed
	case *ast.SelectorExpr:
		return typed.Sel
	}
	return nil
}

// answeredAround says the error a statement's condition drops is answered beside it: its else reads it, its function
// reads it after the statement, or its function read it between its last setting before the statement and the
// statement, as a branch that handled its other failures first (`if err != nil && !errors.Is(err, fs.ErrNotExist)`).
func answeredAround(statement *ast.IfStmt, function ast.Node, failure ast.Expr, info *types.Info) bool {
	if statement.Else != nil && readsError(statement.Else, failure, info, token.NoPos, token.NoPos) {
		return true
	}
	if function == nil {
		return false
	}
	return readsError(function, failure, info, statement.End(), token.NoPos) ||
		readsError(function, failure, info, lastSetting(function, failure, info, statement.Cond.Pos()), statement.Pos())
}

// lastSetting is where the last statement before before that sets the variable failure names ends, the function's
// start where none does or failure names none.
func lastSetting(function ast.Node, failure ast.Expr, info *types.Info, before token.Pos) token.Pos {
	object, set := errorObject(failure, info), function.Pos()
	if object == nil {
		return set
	}
	sets := func(named *ast.Ident) bool {
		return named != nil && (info.Uses[named] == object || info.Defs[named] == object)
	}
	ast.Inspect(function, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.AssignStmt:
			if typed.End() <= before && slices.ContainsFunc(typed.Lhs, func(target ast.Expr) bool { return sets(assignedName(target)) }) {
				set = max(set, typed.End())
			}
		case *ast.ValueSpec:
			if typed.End() <= before && slices.ContainsFunc(typed.Names, sets) {
				set = max(set, typed.End())
			}
		}
		return true
	})
	return set
}

// returnedResult says the error failure names is a named result of a function that holds statement, which that
// function returns to its caller where the statement's body does not set it to what does not read it: a deferred
// function's condition on it drops nothing, and one that joins to it (err = errors.Join(err, ...)) keeps it.
func returnedResult(functions []ast.Node, statement *ast.IfStmt, failure ast.Expr, info *types.Info) bool {
	object := errorObject(failure, info)
	return object != nil && !overwrites(statement, object, info) && slices.ContainsFunc(functions, func(function ast.Node) bool {
		var results *ast.FieldList
		switch typed := function.(type) {
		case *ast.FuncDecl:
			results = typed.Type.Results
		case *ast.FuncLit:
			results = typed.Type.Results
		}
		return results != nil && function.Pos() <= statement.Pos() && statement.End() <= function.End() &&
			slices.ContainsFunc(results.List, func(field *ast.Field) bool {
				return slices.ContainsFunc(field.Names, func(name *ast.Ident) bool { return info.Defs[name] == object })
			})
	})
}

// capturedAndRead says the error failure names is a variable a function literal holding statement captures from the
// function that declares it, which reads it outside the literal: the literal keeps the error for that function, as a
// helper that stops at the first failure does (`if err == nil { p, err = alloc(n) }`).
func capturedAndRead(functions []ast.Node, statement *ast.IfStmt, failure ast.Expr, info *types.Info) bool {
	object := errorObject(failure, info)
	innermost := enclosingFunction(functions, statement)
	if object == nil || innermost == nil || innermost.Pos() <= object.Pos() && object.Pos() < innermost.End() || overwrites(statement, object, info) {
		return false
	}
	declaring := enclosingFunction(functions, &ast.Ident{NamePos: object.Pos(), Name: object.Name()})
	return declaring != nil && reads(declaring, object, info, func(at token.Pos) bool { return at < innermost.Pos() || at >= innermost.End() })
}

// overwrites says the body of a statement whose condition asks its error not nil sets the variable object is to a value
// that does not read it, as err = nil drops the error; one asked nil has no error there to drop.
func overwrites(statement *ast.IfStmt, object types.Object, info *types.Info) bool {
	asked := false
	ast.Inspect(statement.Cond, func(inner ast.Node) bool {
		if failure, isFailure := nilCompared(asExpr(inner), token.NEQ, info); isFailure {
			asked = asked || errorObject(failure, info) == object
		}
		return !asked
	})
	set := false
	ast.Inspect(statement.Body, func(inner ast.Node) bool {
		if assignment, isAssignment := inner.(*ast.AssignStmt); isAssignment {
			kept := slices.ContainsFunc(assignment.Rhs, func(value ast.Expr) bool {
				return reads(value, object, info, func(token.Pos) bool { return true })
			})
			set = set || !kept && slices.ContainsFunc(assignment.Lhs, func(target ast.Expr) bool {
				named := assignedName(target)
				return named != nil && info.Uses[named] == object
			})
		}
		return !set
	})
	return asked && set
}

// asExpr is node as an expression, a nil one where it is none.
func asExpr(node ast.Node) ast.Expr {
	expression, _ := node.(ast.Expr)
	return expression
}

// enclosingFunction is the innermost of functions that holds statement.
func enclosingFunction(functions []ast.Node, statement ast.Node) ast.Node {
	var innermost ast.Node
	for _, function := range functions {
		if function.Pos() <= statement.Pos() && statement.End() <= function.End() && (innermost == nil || innermost.Pos() <= function.Pos()) {
			innermost = function
		}
	}
	return innermost
}

// TestNoErrorConditionDropsTheError refuses a production error condition that drops its error
// (implicit-invariants/swallowed-conditions): `if err == nil { use(v) }` with nothing after it loses every failure
// the branch was not taken for, and `if err != nil && len(data) == 0 { return err }` accepts a partial read with its
// error. The branch's else or what follows it answers the error, or the condition asks what it means of the error
// (errors.Is). Every production file of the module is read by its types, so the tree holds none; tests come later.
func TestNoErrorConditionDropsTheError(t *testing.T) {
	t.Parallel()
	const fixture = `package p
import "context"
func load() (int, error) { return 0, nil }
func is(err error) bool  { return err != nil }

func read(strict bool) (int, error) {
	value, err := load()
	if err == nil {
		return value, nil
	}
	if _, statErr := load(); statErr == nil {
		value++
	}
	if _, openErr := load(); openErr == nil {
		value++
	} else if is(openErr) {
		return 0, openErr
	}
	if err != nil && strict {
		return 0, err
	}
	if err != nil && !is(err) {
		return 0, err
	}
	var ignored error
	if ignored == nil {
		value++
	}
	ignored = nil
	if _, err := load(); err != nil && value > 0 {
		return 0, err
	}
	_, readErr := load()
	if readErr != nil && !is(readErr) {
		return 0, readErr
	}
	if readErr == nil {
		value++
	}
	_, lateErr := load()
	if lateErr != nil {
		return 0, lateErr
	}
	_, lateErr = load()
	if lateErr == nil {
		value++
	}
	return value, err
}

func settled() (err error) {
	defer func() {
		if err != nil && strict() {
			err = nil
		}
	}()
	_, err = load()
	return err
}

func strict() bool { return true }

func wrap(err error) error { return err }

func gathered() error {
	var err error
	next := func() int {
		if err == nil {
			_, err = load()
		}
		return 0
	}
	next()
	return err
}

func recorded() (err error) {
	defer func() {
		if err != nil && strict() {
			value := 0
			value++
		}
	}()
	_, err = load()
	return err
}

func joined() (err error) {
	defer func() {
		if err != nil && strict() {
			err = wrap(err)
		}
	}()
	_, err = load()
	return err
}
func conditions(ctx context.Context, enabled bool, r struct{ Err error }) {
	if _, err := load(); err != nil && enabled && !is(err) {}
	if _, err := load(); enabled && (err != nil && !is(err)) {}
	if context.Cause(ctx) == nil && enabled {}
	if ctx.Err() == nil {}
	if r.Err == nil {}
	if _, bad := load(); enabled && (bad != nil && strict()) {}
	if _, bad := load(); bad != nil && enabled && strict() {}
	if _, first := load(); first != nil && (enabled || strict()) {}
	if _, second := load(); second != nil && enabled && !strict() {}
}
`
	checkErrorSites(t, fixture, []string{"11: statErr", "26: ignored", "30: err", "45: lateErr", "53: err",
		"103: bad", "104: bad", "105: first", "106: second"}, errorConditionDrops, "dropping_error_condition", "an error condition drops its error; name it in the else or after, or ask what it means of it (errors.Is)")
}
