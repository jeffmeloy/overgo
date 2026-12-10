package landing

import (
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestWholeTreeRunDiscoversEveryTaggedPackage holds the invariants stage's whole-tree run to every test file that
// builds only under the wholetree tag, wherever it is and whatever it is named (SQA-724): a hand-kept list of packages
// and a file suffix had left one elsewhere run by no stage, a test built by no tag and one by another tag apart.
func TestWholeTreeRunDiscoversEveryTaggedPackage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	test := func(tag, name string) string {
		header := "package p\n\nimport \"testing\"\n\nfunc " + name + "(t *testing.T) {}\n"
		if tag != "" {
			header = "//go:build " + tag + "\n\n" + header
		}
		return header
	}
	writeModule(t, root, map[string]string{
		"go.mod":                             "module fixture\n\ngo 1.26\n",
		"internal/far/far_wholetree_test.go": test("wholetree", "TestFar"),
		"cmd/named/reads_tree_test.go":       test("wholetree", "TestNamedOtherwise"),
		"internal/plain/plain_test.go":       test("", "TestPlain"),
		"internal/model/model_test.go":       test("modeltest", "TestModel"),
	})
	args := testcheck.Must(wholeTreeRun(root))(t)
	want := []string{"-tags", "wholetree", "-run", "^(TestFar|TestNamedOtherwise)$", "./cmd/named", "./internal/far"}
	if !slices.Equal(args, want) {
		t.Fatalf("the whole-tree run is %q; want %q", args, want)
	}
}
