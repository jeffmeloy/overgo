package repoanalysis

import (
	"bytes"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/testcheck"
)

// unsetFlagList keeps the command flags nothing sets, which only shrinks as each is deleted with the code only it
// reached (delete-dead-code/unused-flags).
const unsetFlagList = "testdata/unset_flags.txt"

// flagDefiners are the flag package's definitions a command's flag is declared by, with the number of arguments each
// takes and the place of the flag's name among them.
var flagDefiners = map[string][2]int{
	"Bool": {3, 0}, "String": {3, 0}, "Int": {3, 0}, "Int64": {3, 0}, "Uint": {3, 0}, "Uint64": {3, 0}, "Float64": {3, 0},
	"Duration": {3, 0}, "Func": {3, 0}, "BoolFunc": {3, 0}, "Var": {3, 1}, "BoolVar": {4, 1}, "StringVar": {4, 1},
	"IntVar": {4, 1}, "Int64Var": {4, 1}, "UintVar": {4, 1}, "Uint64Var": {4, 1}, "Float64Var": {4, 1},
	"DurationVar": {4, 1}, "TextVar": {4, 1},
}

// repositoryCommands are the commands that work the repository, whose flags the census holds: the gate, the loop, the
// plan, the checks and the findings (delete-dead-code/unused-flags: 168 flags on 2026-12-06, a harness for an operator
// nobody runs). A product command's flags are its users', whom no file names.
var repositoryCommands = []string{"cmd/finding/", "cmd/gate/", "cmd/loop/", "cmd/plan/", "cmd/validate/"}

// flagRecords are the files that describe work rather than do it, the plan and the findings register, whose rows name a
// flag they would delete as readily as one they use.
var flagRecords = []string{"docs/plan.json", "docs/sqa_findings.json"}

// flagSetters are the text files the census reads for a flag's setter.
var flagSetters = []string{".go", ".md", ".json", ".sh", ".ps1", ".txt", ".yml", ".yaml", ".toml", ".py", ".cmd", ".bat"}

// unsetFlags lists, as "file -name", each flag one of commands declares by a literal name that nothing among
// files sets: no file but the one declaring it (whose usage and comments name its own flags) names it as -name or
// --name (a caller, a test, a document, a script or a record), and no Go file of the same command but that one, nor
// any test, names it as a string ("name", "-name" or "name=...",
// as flag.Set or arguments a command builds do).
func unsetFlags(t *testing.T, commands []string, files map[string][]byte) []string {
	t.Helper()
	dashed, quoted := map[string][]string{}, map[string][]string{}
	for path, data := range files {
		for name := range dashedNames(data) {
			dashed[name] = append(dashed[name], path)
		}
		if strings.HasSuffix(path, ".go") {
			for name := range quotedNames(data) {
				quoted[name] = append(quoted[name], path)
			}
		}
	}
	var unset []string
	for path, data := range files {
		inCommand := func(command string) bool { return strings.HasPrefix(path, command) }
		if !slices.ContainsFunc(commands, inCommand) || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			continue
		}
		syntax := testcheck.Must(parser.ParseFile(token.NewFileSet(), path, data, parser.SkipObjectResolution))(t)
		command := filepath.ToSlash(filepath.Dir(path)) + "/"
		ast.Inspect(syntax, func(node ast.Node) bool {
			call, isCall := node.(*ast.CallExpr)
			if !isCall {
				return true
			}
			selector, isSelector := call.Fun.(*ast.SelectorExpr)
			if !isSelector {
				return true
			}
			shape, defines := flagDefiners[selector.Sel.Name]
			if !defines || len(call.Args) != shape[0] {
				return true
			}
			literal, isLiteral := call.Args[shape[1]].(*ast.BasicLit)
			if !isLiteral || literal.Kind != token.STRING {
				return true
			}
			name := testcheck.Must(strconv.Unquote(literal.Value))(t)
			setBy := func(other string) bool {
				return other != path && (strings.HasPrefix(other, command) || strings.HasSuffix(other, "_test.go"))
			}
			elsewhere := func(other string) bool { return other != path }
			if !slices.ContainsFunc(dashed[name], elsewhere) && !slices.ContainsFunc(quoted[name], setBy) {
				unset = append(unset, path+" -"+name)
			}
			return true
		})
	}
	slices.Sort(unset)
	return slices.Compact(unset)
}

// isFlagByte says whether b continues a flag's name.
func isFlagByte(b byte) bool {
	return b == '-' || b == '_' || b == '.' || '0' <= b && b <= '9' || 'a' <= b && b <= 'z' || 'A' <= b && b <= 'Z'
}

// dashedNames are the names data writes as -name or --name, each a whole word.
func dashedNames(data []byte) map[string]bool {
	names := map[string]bool{}
	for index := 0; index < len(data); index++ {
		if data[index] != '-' || index > 0 && isFlagByte(data[index-1]) {
			continue
		}
		start := index + 1
		if start < len(data) && data[start] == '-' {
			start++
		}
		end := start
		for end < len(data) && isFlagByte(data[end]) {
			end++
		}
		if name := strings.TrimRight(string(data[start:end]), "."); name != "" && name[0] != '-' {
			names[name] = true
		}
		index = end
	}
	return names
}

// quotedNames are the names data writes as a string of its own, "name", "-name" or "--name", or as one that sets it,
// "name=..." or "-name=...".
func quotedNames(data []byte) map[string]bool {
	names := map[string]bool{}
	for index := 0; index < len(data); index++ {
		if data[index] != '"' {
			continue
		}
		start := index + 1
		for start < len(data) && start < index+3 && data[start] == '-' {
			start++
		}
		end := start
		for end < len(data) && isFlagByte(data[end]) {
			end++
		}
		if end < len(data) && end > start && (data[end] == '"' || data[end] == '=') {
			names[string(data[start:end])] = true
		}
		if end < len(data) && data[end] == '"' {
			index = end
		}
	}
	return names
}

// TestEveryFlagIsSetSomewhere holds every command flag to something that sets it (delete-dead-code/unused-flags):
//   - a flag of a command that works the repository is unset when no file but its own names it as -name or --name and
//     no Go file of its command but its own, nor any test, names it as a string; a longer flag that begins with its
//     name does not set it, nor does a string in another package; a product command's flags are not held
//   - the plan and the findings register (flagRecords) set nothing
//   - the checkout's unset flags = the entries of unsetFlagList, both ways: a new unset flag is refused, as is a listed
//     one something sets or no command declares, so the list only shrinks
func TestEveryFlagIsSetSomewhere(t *testing.T) {
	t.Parallel()
	const declared = "package main\n\nimport \"flag\"\n\nvar (\n\tdocumented = flag.Bool(\"documented\", false, \"\")\n" +
		"\ttested = flag.String(\"tested\", \"\", \"\")\n\tbuilt = flag.Int(\"built\", 0, \"\")\n\tidle = flag.Duration(\"idle\", 0, \"\")\n" +
		"\tprefixed = flag.Bool(\"max\", false, \"\")\n\tforeign = flag.Bool(\"foreign\", false, \"\")\n)\n\nfunc main() {\n\tvar into string\n" +
		"\tflag.StringVar(&into, \"into\", \"\", \"\")\n}\n"
	fixture := map[string][]byte{
		"cmd/tool/main.go":            []byte(declared),
		"cmd/tool/run.go":             []byte("package main\n\nvar arguments = []string{\"-built=3\"}\n"),
		"cmd/tool/main_test.go":       []byte("package main\n\nvar called = []string{\"tested\", \"x\"}\n"),
		"docs/tool.md":                []byte("Run `go run ./cmd/tool --documented -max-depth 2`; it writes -into.\n"),
		"internal/other/other.go":     []byte("package other\n\nvar key = \"foreign\"\n"),
		"internal/other/other_doc.md": []byte("x-idle is no flag\n"),
		"cmd/product/main.go":         []byte("package main\n\nimport \"flag\"\n\nvar users = flag.Bool(\"users\", false, \"\")\n"),
	}
	if got, want := unsetFlags(t, []string{"cmd/tool/"}, fixture), []string{"cmd/tool/main.go -foreign", "cmd/tool/main.go -idle", "cmd/tool/main.go -max"}; !slices.Equal(got, want) {
		t.Fatalf("the fixture's unset flags read %q, want %q", got, want)
	}

	repository := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	listed := testcheck.Must(gitauthority.Query(t.Context(), repository, "ls-files", "-z"))(t)
	files := map[string][]byte{}
	for path := range strings.SplitSeq(strings.TrimRight(string(listed), "\x00"), "\x00") {
		if path == "internal/repoanalysis/"+unsetFlagList || slices.Contains(flagRecords, path) || !slices.Contains(flagSetters, filepath.Ext(path)) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(repository, filepath.FromSlash(path)))
		if errors.Is(err, fs.ErrNotExist) {
			continue // a file the change deletes is listed until it lands
		}
		testcheck.NoError(t, err)
		files[path] = data
	}
	census := unsetFlags(t, repositoryCommands, files)
	var kept []string
	for line := range bytes.Lines(testcheck.Must(os.ReadFile(filepath.FromSlash(unsetFlagList)))(t)) {
		if entry := strings.TrimSpace(string(line)); entry != "" {
			kept = append(kept, entry)
		}
	}
	for _, entry := range census {
		if !slices.Contains(kept, entry) {
			t.Errorf("%s is a flag nothing sets: delete it with the code only it reaches, or set it where it is used; %s only shrinks", entry, unsetFlagList)
		}
	}
	for _, entry := range kept {
		if !slices.Contains(census, entry) {
			t.Errorf("%s lists %s, which something sets now or no command declares: take it off the list", unsetFlagList, entry)
		}
	}
}
