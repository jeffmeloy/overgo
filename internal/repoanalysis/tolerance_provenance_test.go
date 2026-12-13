package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"maps"
	"math"
	"path"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// roundoffHome is the package that alone writes a float format's unit roundoff or machine epsilon (roundoff.F32,
// roundoff.F64 and their epsilons), a package of constants alone, so the census reads them as definitions: production's
// derived bounds and the tests' rounding bounds read them there.
const roundoffHome = "internal/roundoff"

// roundoffAllowance is, by file, how many epsilon writes still stand outside roundoffHome (writtenRoundoffs), each
// file's count only falling: cmd/validate/parity_bounds.go's f32Ulp and f64Ulp move to the home once the row changing
// cmd/validate lands (its gamma and testcheck's are then one function, which a command reaches).
var roundoffAllowance = map[string]int{"cmd/validate/parity_bounds.go": 2}

// toleranceAllowance is, by package directory, how many comparison tolerances its tests still set without saying
// where they come from, as the census reads them (decidingNumbers, its tolerance place, a test helper's tolerance
// argument among them). A package is finished when it is not listed: each of its tolerances is derived (the operation's
// and the dtype's roundings, testcheck.MixedRoundingBound and RequireRounded; a finite difference's truncation and
// rounding, testcheck.RequireGradient), read from the record that measured it, a recorded owner decision, or a
// definition; or its comparison demands bit equality. A listed package's count may only fall, and the allowance falls
// with it.
var toleranceAllowance = map[string]int{
	"cmd/comfy-reference":       6,
	"cmd/evaluate":              9,
	"cmd/loop":                  2,
	"cmd/seam-align":            2,
	"cmd/train":                 6,
	"internal/adaptiveparity":   12,
	"internal/audiodsp":         5,
	"internal/bridgegraph":      1,
	"internal/composition":      2,
	"internal/cuda/cublas":      6,
	"internal/cuda/executor":    73,
	"internal/densecausal":      12,
	"internal/densecausaltrain": 13,
	"internal/devicegrad":       3,
	"internal/devicemath":       14,
	"internal/diffusionimage":   43,
	"internal/e4btrain":         2,
	"internal/evaluation":       11,
	"internal/hfconvert":        1,
	"internal/hfgguf":           1,
	"internal/hostmath":         10,
	"internal/hostoptimizer":    5,
	"internal/hybridtrain":      2,
	"internal/inference":        23,
	"internal/landing":          4,
	"internal/latentimage":      76,
	"internal/latentvideo":      78,
	"internal/loop":             2,
	"internal/loratrain":        2,
	"internal/media":            9,
	"internal/mediacapability":  7,
	"internal/model":            7,
	"internal/modelartifact":    1,
	"internal/optimizer":        12,
	"internal/oscillatorimage":  21,
	"internal/peft":             3,
	"internal/projector":        30,
	"internal/rae":              2,
	"internal/routedlm":         19,
	"internal/sampling":         18,
	"internal/scorecard":        8,
	"internal/scratchmodel":     11,
	"internal/scratchtrain":     1,
	"internal/sensenovarecipe":  7,
	"internal/seq2seq":          8,
	"internal/seriesforecast":   35,
	"internal/server":           11,
	"internal/speechsynth":      32,
	"internal/strataspec":       4,
	"internal/tabularicl":       3,
	"internal/tensorstats":      8,
	"internal/testutil":         5,
	"internal/thoughtbank":      16,
	"internal/vitencoder":       11,
	"internal/webuilane":        1,
}

// TestEveryToleranceSaysWhereItComesFrom holds every package's tests to the tolerances toleranceAllowance leaves them:
// a package not listed sets none without provenance, a listed one exactly its count, so a new unexplained tolerance
// anywhere fails, and a migrated one must lower the count. It holds the rounding arithmetic to its one home: no file
// outside roundoffHome but the files roundoffAllowance lists writes a format's unit roundoff or epsilon, as a literal (2^-24, 2^-23, 2^-53, 2^-52) or as
// math.Nextafter(1, 2) - 1. The fixture pins the epsilon forms the rule reads.
func TestEveryToleranceSaysWhereItComesFrom(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const epsilons = `package probe

import "math"

const unit = 0x1p-24 // want

var gap = math.Nextafter32(1, 2) - 1 // want

var wide = (math.Nextafter(1, 2) - 1) * 4 // want

var decimal = 2.220446049250313e-16 // want

var narrowDecimal = 1.1920929e-7 // want

var next = math.Nextafter32(1, 2)

var half = 0x1p-1
`
	testcheck.WriteTextFile(t, root, "internal/probe/epsilon.go", epsilons)
	testcheck.WriteTextFile(t, root, "internal/roundoff/roundoff.go", "package roundoff\n\nconst F32 = 0x1p-24\n")
	fixture := testcheck.Must(gosyntax.DiscoverGo(root, "internal"))(t)
	var want []string
	for index, line := range strings.Split(epsilons, "\n") {
		if strings.HasSuffix(line, "// want") {
			want = append(want, fmt.Sprintf("internal/probe/epsilon.go:%d", index+1))
		}
	}
	if got := testcheck.Must(writtenRoundoffs(fixture))(t); !slices.Equal(got, want) {
		t.Fatalf("the fixture's epsilons outside the home = %q, want %q", got, want)
	}

	written := map[string][]string{}
	for _, site := range testcheck.Must(writtenRoundoffs(testcheck.Must(liveTree())(t)))(t) {
		file, _, _ := strings.Cut(site, ":")
		written[file] = append(written[file], site)
	}
	for _, file := range slices.Sorted(maps.Keys(written)) {
		switch count, allowed := len(written[file]), roundoffAllowance[file]; {
		case count > allowed:
			t.Errorf("%s writes a float format's unit roundoff or epsilon (%d allowed): read roundoff.F32, roundoff.F64 or their epsilons (%s)", strings.Join(written[file], ", "), allowed, roundoffHome)
		case count < allowed:
			t.Errorf("%s writes %d epsilons, fewer than the %d allowed: lower its allowance to %d", file, count, allowed, count)
		}
	}
	for file, allowed := range roundoffAllowance {
		if _, open := written[file]; !open {
			t.Errorf("%s writes no epsilon: remove its allowance of %d", file, allowed)
		}
	}

	sites := map[string][]string{}
	for _, number := range testcheck.Must(liveDecidingNumbers())(t) {
		if number.class == numberTolerance {
			dir := path.Dir(number.file)
			sites[dir] = append(sites[dir], fmt.Sprintf("%s:%d (%s)", number.file, number.line, number.function))
		}
	}
	total := 0
	for _, dir := range slices.Sorted(maps.Keys(sites)) {
		count, allowed := len(sites[dir]), toleranceAllowance[dir]
		total += count
		switch {
		case count > allowed:
			t.Errorf("%s sets %d tolerances without provenance, %d allowed: derive each from the operation and dtype (testcheck.RequireRounded, testcheck.MixedRoundingBound), a finite difference's step (testcheck.RequireGradient), the record that measured it or an owner's recorded decision, or demand bit equality:\n\t%s",
				dir, count, allowed, strings.Join(sites[dir], "\n\t"))
		case count < allowed:
			t.Errorf("%s sets %d tolerances without provenance, fewer than the %d allowed: lower its allowance to %d", dir, count, allowed, count)
		}
	}
	for dir, allowed := range toleranceAllowance {
		if _, open := sites[dir]; !open {
			t.Errorf("%s sets no tolerance without provenance: remove its allowance of %d", dir, allowed)
		}
	}
	t.Logf("tolerances without provenance: %d in %d packages", total, len(sites))
}

// writtenRoundoffs lists, as file:line, each place outside roundoffHome and testdata that writes a float format's unit
// roundoff or machine epsilon: a literal equal to 2^-24 or 2^-23 once rounded to float32, or to 2^-53 or 2^-52, or
// math.Nextafter32(1, 2) - 1 and math.Nextafter(1, 2) - 1.
func writtenRoundoffs(snapshot gosyntax.Snapshot) ([]string, error) {
	epsilon := func(literal *ast.BasicLit) bool {
		if literal.Kind != token.FLOAT {
			return false
		}
		value, _ := constant.Float64Val(constant.MakeFromLiteral(literal.Value, literal.Kind, 0))
		narrow := float64(float32(value))
		return narrow == math.Ldexp(1, -24) || narrow == math.Ldexp(1, -23) || value == math.Ldexp(1, -53) || value == math.Ldexp(1, -52)
	}
	nextAboveOne := func(expression ast.Expr) bool {
		call, isCall := ast.Unparen(expression).(*ast.CallExpr)
		if !isCall || len(call.Args) != 2 {
			return false
		}
		selector, isSelector := call.Fun.(*ast.SelectorExpr)
		if !isSelector || !isNamed(selector.X, "math") || selector.Sel.Name != "Nextafter" && selector.Sel.Name != "Nextafter32" {
			return false
		}
		first, isFirst := call.Args[0].(*ast.BasicLit)
		second, isSecond := call.Args[1].(*ast.BasicLit)
		return isFirst && isSecond && first.Value == "1" && second.Value == "2"
	}
	one := func(expression ast.Expr) bool {
		literal, isLiteral := ast.Unparen(expression).(*ast.BasicLit)
		return isLiteral && literal.Value == "1"
	}
	var sites []string
	for _, file := range snapshot.Files {
		if strings.Contains("/"+file.Path, "/testdata/") || path.Dir(file.Path) == roundoffHome {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, fmt.Errorf("written roundoffs: parse %s: %w", file.Path, err)
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.BasicLit:
				if epsilon(typed) {
					sites = append(sites, fmt.Sprintf("%s:%d", file.Path, file.Line(typed.Pos())))
				}
			case *ast.BinaryExpr:
				if typed.Op == token.SUB && nextAboveOne(typed.X) && one(typed.Y) {
					sites = append(sites, fmt.Sprintf("%s:%d", file.Path, file.Line(typed.Pos())))
				}
			}
			return true
		})
	}
	return slices.Compact(sites), nil
}
