package landing

import (
	"io"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestALandingWritesNoCount verifies that a landing never rewrites a test
// file's stored count (even if a test logs a legacy ceiling-fell line), and
// includes logged whole-tree shape counts in the commit message.
func TestALandingWritesNoCount(t *testing.T) {
	t.Parallel()
	const ceilingFile = "internal/repoanalysis/ceiling_test.go"
	const legacyFall = "ceiling fell: lineCeiling of " + ceilingFile + " from 5 to 3"
	const shapeLog = "shape count: value_then_check=12"
	ceiling := "package repoanalysis\n\nimport \"testing\"\n\n" +
		"// lineCeiling is a fixture constant that must never be rewritten by a landing.\n" +
		"const lineCeiling = 5\n\n" +
		"func TestShapeCountReported(t *testing.T) {\n" +
		"\tt.Log(" + strconv.Quote(legacyFall) + ")\n" +
		"\tt.Log(" + strconv.Quote(shapeLog) + ")\n" +
		"}\n"

	fixture := newCheckedFixture(t, map[string]string{
		"internal/p/p.go":      "package p\n\nfunc a() string { return \"base\" }\n",
		"internal/p/p_test.go": "package p\n\nimport \"testing\"\n\nfunc TestShipped(t *testing.T) {\n\tif a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n",
		ceilingFile:            ceiling,
	}, shippedCheck)
	fixture.git("config", "core.autocrlf", "false")
	editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Files = []string{"internal/p"} })
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "fixture ready")

	fixture.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	message := []byte("row/do: verify no count is rewritten\n\nCause: test landing without count rewrites.\nPredicted effect: first-output holds.\n")
	landed := testcheck.Must(Run(t.Context(), Options{
		Repo:    fixture.repo,
		Ref:     "row/do",
		Message: message,
		Log:     io.Discard,
	}))(t)

	if committed := fixture.git("show", landed+":"+ceilingFile); committed != strings.TrimSpace(ceiling) {
		t.Errorf("landing rewrote %s in commit:\ngot:\n%s\nwant:\n%s", ceilingFile, committed, strings.TrimSpace(ceiling))
	}
	if held := heldFile(fixture, ceilingFile); held != ceiling {
		t.Errorf("landing rewrote %s in checkout:\ngot:\n%s\nwant:\n%s", ceilingFile, held, ceiling)
	}
	if body := fixture.git("log", "-1", "--format=%B", landed); !strings.Contains(body, "Shape counts: value_then_check=12") {
		t.Errorf("landing commit message missing Shape counts line:\n%s", body)
	}
}
