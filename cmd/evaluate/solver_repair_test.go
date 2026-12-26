package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"overgo/internal/checked"
	"overgo/internal/peft"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// A machine consumes the whole reply. A different string in a well-formed
// call is a wrong answer, but never qualifies as a malformed call.
type solverCase struct {
	family, request, key, value string
	encoded                     bool
}

func solverJSON(value any) string {
	b, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func (c solverCase) want() string {
	if c.key == "" {
		return c.value
	}
	var args any = map[string]string{c.key: c.value}
	if c.encoded {
		args = solverJSON(args)
	}
	return solverJSON(struct {
		Name      string `json:"name"`
		Arguments any    `json:"arguments"`
	}{c.family, args})
}

func (c solverCase) score(reply string) string {
	if c.key == "" {
		if strings.TrimSpace(reply) == c.value {
			return "correct"
		}
		return "wrong"
	}
	var doc any
	if !utf8.ValidString(reply) {
		return "invalid JSON"
	}
	if err := strictjson.DecodeBytes([]byte(reply), &doc); err != nil {
		return "invalid JSON: " + err.Error()
	}
	call, ok := doc.(map[string]any)
	raw := call["arguments"]
	if c.encoded {
		s, isString := raw.(string)
		if !isString {
			return "invalid call"
		}
		if err := strictjson.DecodeBytes([]byte(s), &raw); err != nil {
			return "invalid call: " + err.Error()
		}
	}
	args, argsOK := raw.(map[string]any)
	value, valueOK := args[c.key].(string)
	if !ok || len(call) != 2 || call["name"] != c.family || !argsOK || len(args) != 1 || !valueOK {
		return "invalid call"
	}
	if value != c.value {
		return "wrong"
	}
	return "correct"
}

// Different APIs, operations and literal sources on the two sides. There
// is no copy of a development payload under another function name.
func solverPool(held bool) []solverCase {
	var pool []solverCase
	add := func(name, key string, values ...string) {
		for index, value := range values {
			// Cover both native JSON objects and the wire format that
			// serializes the arguments object into a JSON string.
			encoded := index%2 == 1
			request := solverRequest(name, key, value, encoded)
			if index == 0 || index%5 == 4 {
				request = "Output only a raw JSON object with no Markdown. " + request
			}
			pool = append(pool, solverCase{name, request, key, value, encoded})
		}
	}
	if !held {
		add("open_file", "path", "notes.txt", `C:\tmp\new\raw.csv`, `\\host\share\book\`, `docs/"review"/v2.txt`, `C:\User Files\x\foo`, `C:\bin\test\run.bat`, `\\?\C:\release\`, `draft\u1234\0`, "a\tb.txt", `"Q:\new\3"`, `c:\notes\b\done\`, `../a\b"c"d`)
		add("record_message", "body", "received", "Alice said \"no\".\nBob said \"yes\".", "line one\r\nline two", `She said: "use \"quotes\"."`, "alpha\tbeta\ngamma\tdelta", "A\n\nB\n", " first and last ", `literal \n, then "\t"`, `the last character is a slash: \`, "quote \"\nbackslash \\", "x\ny\nz", `Sam replied: "It's \"fine\"."`)
		add("compile_pattern", "regex", "^cat$", `^\w+\s+\d{2,4}$`, `\b(foo|bar)\b`, `(?<value>[^"\\]+)`, `^\\server\\.*$`, `\A(?i:abc)\Z`, `[\x00-\x1f]`, `(\w+)\s+\1`, `^"(?:\\.|[^"])*"$`, `\p{Letter}+\d?`, `[\t\n\r]+`, `\Q[a-z]\E`)
	} else {
		add("store_query", "sql", "SELECT 1", `SELECT "a" FROM "b"`, "SELECT id\nFROM users\nWHERE name = 'O''Brien'", `SELECT '\x' AS "val"`, `LIKE '%\_%' ESCAPE '\'`, "BEGIN;\n\tCOMMIT;", `SELECT '{"x":"y"}'::json`, `UPDATE t SET x='"a"'`, "SELECT 'a\nb'", `SELECT E'\\t'`, `COPY "t" FROM 'd:\in'`, "SELECT\t*\tFROM\tt")
		add("enqueue_event", "payload", "null", `{"id":1,"ok":true}`, `["a","b"]`, `{"line":"a\nb"}`, `{"x":"\u0041"}`, `{"p":"\\tmp"}`, "{\n  \"id\": 7\n}", `"a\"b"`, `{"nested":{"a":[]}}`, `[true,false,null]`, `{"a":1,"a":2}`, `{"quote":"\""}`)
		add("render_fragment", "html", "<b>ok</b>", `<a href="/a?b=1&c=2">go</a>`, "<p>a</p>\n<p>b</p>", `<div data-x='{"n":3}'>`, `<span title="&quot;">`, "<pre>\ta\n\tb</pre>", `<!-- "x" -->`, `<img alt="a\b">`, `<script>let s="\n"</script>`, `<p title='"test"'>`, "<br>\r\n<br>", `<i id="x">"ok"</i>`)
		add("schedule_job", "command", "pwd", `printf '%s\n' "$HOME"`, "echo start && \\\n  echo done", `sed 's/\./\\./g'`, `awk '{print $1 "\t" $2}'`, `echo '{"ok":true}'`, "cat <<EOF\na\nEOF", `tr -d '\r'`, `echo "a\"b"`, `grep -E '\s+\w+'`, "true\n# end", `printf '\033[0m'`)
	}
	// Interleave operations so a first-N screen does not spend one family first.
	var result []solverCase
	for i := range 12 {
		for j := i; j < len(pool); j += 12 {
			result = append(result, pool[j])
		}
	}
	return result
}

var solverAnchors = []solverCase{
	{"arithmetic", "What is 17 times 6? Reply with just the number.", "", "102", false},
	{"geography", "What is the capital of Japan? Reply with only the city name.", "", "Tokyo", false},
	{"code", "In Go, what does len([]int{2, 4, 8}) return? Answer with only the number.", "", "3", false},
	{"language", "Translate the English word dog into Spanish. Reply with one lowercase word.", "", "perro", false},
}

func solverNorm(x []float32) float64 {
	// Accumulate in magnitude order so a signed permutation has exactly
	// the same computed norm, including the last bit.
	squares := make([]float64, len(x))
	for i, v := range x {
		squares[i] = float64(v) * float64(v)
	}
	slices.Sort(squares)
	var sum float64
	for _, v := range squares {
		sum += v
	}
	return math.Sqrt(sum)
}

// A rank-one matrix's spectral and Frobenius norms are both ||up|| ||down||.
// Bound the actual F32 factors, leaving one part per million for rounding.
func solverModule(key, change []float32, bound float64) (peft.Module, error) {
	m := peft.Module{In: len(key), Out: len(change), Rank: 1, Alpha: 1, Down: slices.Clone(key), Up: slices.Clone(change)}
	if !checked.PositiveFinite64(bound) {
		return peft.Module{}, fmt.Errorf("invalid norm bound %g", bound)
	}
	for i, factor := range [][]float32{m.Down, m.Up} {
		scale := 1 / solverNorm(factor)
		if i == 1 {
			scale *= bound * (1 - 1e-6)
		}
		for j, v := range factor {
			factor[j] = float32(float64(v) * scale)
		}
	}
	if err := checkSolverModule(m, len(key), len(change), bound); err != nil {
		return peft.Module{}, err
	}
	return m, nil
}

func checkSolverModule(m peft.Module, in, out int, bound float64) error {
	if m.In != in || m.Out != out || m.Rank != 1 || m.Alpha != 1 || !checked.PositiveFinite64(bound) {
		return fmt.Errorf("wrong rank, scale, geometry or bound")
	}
	a := peft.Adapter{Config: peft.Config{Rank: 1, Alpha: 1}, Modules: map[string]peft.Module{"mlp.down_proj": m}}
	if err := a.Validate(); err != nil {
		return err
	}
	if n := solverNorm(m.Down) * solverNorm(m.Up); !checked.PositiveFinite64(n) || n > bound {
		return fmt.Errorf("rounded update norm %g outside (0,%g]", n, bound)
	}
	return nil
}

// Independent random signs and permutations preserve the actual rounded
// factor magnitudes, without using the case labels or golden answers.
func randomSolverModule(m peft.Module, seed uint64) peft.Module {
	rng := rand.New(rand.NewPCG(seed, 1))
	m.Down, m.Up = slices.Clone(m.Down), slices.Clone(m.Up)
	for _, x := range [][]float32{m.Down, m.Up} {
		rng.Shuffle(len(x), func(i, j int) { x[i], x[j] = x[j], x[i] })
		for i := range x {
			if rng.Uint32()&1 != 0 {
				x[i] = -x[i]
			}
		}
	}
	return m
}

func TestSolverRepairCases(t *testing.T) {
	encoded := solverPool(false)[3]
	plain := encoded
	plain.encoded = false
	if encoded.score(plain.want()) != "invalid call" || plain.score(encoded.want()) != "invalid call" {
		t.Fatal("accepted the wrong arguments representation")
	}
	families, values := map[string]int{}, map[string]bool{}
	for split, cases := range [][]solverCase{solverPool(false), solverPool(true), argumentCases()} {
		for _, c := range cases {
			other, seen := families[c.family]
			if seen && other != split || values[c.value] || c.score(c.want()) != "correct" {
				t.Fatalf("duplicated or unscorable %+v", c)
			}
			families[c.family], values[c.value] = split, true
			altered := c
			altered.value = "an unrelated value"
			if c.opening() != altered.opening() || !strings.HasPrefix(c.want(), c.opening()) {
				t.Fatalf("invalid prefix %+v", c)
			}
			wrapped := "```json\n" + c.want() + "\n```"
			if !c.unfenced(wrapped, c.score(wrapped)) || c.unfenced(wrapped, "exhausted") || c.unfenced(wrapped+" extra", "invalid JSON") || altered.unfenced(wrapped, "invalid JSON") {
				t.Fatalf("incorrect fence control %+v", c)
			}
		}
	}
	c := solverPool(false)[0]
	for reply, want := range map[string]string{
		`{"arguments":{"path":"notes.txt"},"name":"open_file"}`:                    "correct",
		`{"arguments":{"path":"missing"},"name":"open_file"}`:                      "wrong",
		`{"arguments":null,"name":"open_file"}`:                                    "invalid call",
		`{"arguments":{"path":1},"name":"open_file"}`:                              "invalid call",
		`{"arguments":{"path":"notes.txt","path":"notes.txt"},"name":"open_file"}`: "invalid JSON",
		c.want() + " {}": "invalid JSON", c.want() + "\nextra": "invalid JSON", "null": "invalid call",
	} {
		if got, _, _ := strings.Cut(c.score(reply), ":"); got != want {
			t.Errorf("%q scored %s, want %s", reply, got, want)
		}
	}
}

func TestSolverRepairRoundedBound(t *testing.T) {
	key := []float32{5, -1, 3, 4}
	m := testcheck.Must(solverModule(key, []float32{7, 11, 2}, 0.4))(t)
	control := randomSolverModule(m, 1)
	testcheck.NoError(t, checkSolverModule(control, 4, 3, 0.4))
	if reflect.DeepEqual(control, m) || !reflect.DeepEqual(control, randomSolverModule(m, 1)) || solverNorm(m.Down)*solverNorm(m.Up) != solverNorm(control.Down)*solverNorm(control.Up) {
		t.Fatal("unmatched random edit")
	}
	for _, corrupt := range []func(*peft.Module){
		func(m *peft.Module) { m.In++ }, func(m *peft.Module) { m.Rank++ }, func(m *peft.Module) { m.Alpha++ },
		func(m *peft.Module) { m.Up = []float32{0, 0, 0} }, func(m *peft.Module) { m.Up = []float32{0, 0, 1} },
		func(m *peft.Module) { m.Up = []float32{0, float32(math.NaN()), 0} }, func(m *peft.Module) { m.Down = nil },
	} {
		bad := m
		corrupt(&bad)
		if checkSolverModule(bad, 4, 3, 0.4) == nil {
			t.Fatal("accepted invalid edit")
		}
	}
}

// Supply only the fields named by the API. No value or output bytes enter
// this control. The encoded variant requires one more level of quoting.
func (c solverCase) opening() string {
	if c.key == "" {
		return ""
	}
	args := "{" + solverJSON(c.key) + `:"`
	if c.encoded {
		args = strings.TrimSuffix(solverJSON(args), `"`)
	}
	return `{"name":` + solverJSON(c.family) + `,"arguments":` + args
}

// These literal sources and API names occur in neither side of the first
// diagnostic. Keep both representations in each family and score every call.
func argumentCases() []solverCase {
	var calls []solverCase
	for _, op := range []struct {
		name, key string
		values    []string
	}{
		{"caption_frame", "caption", []string{"Fog roll", "Café\nHarbor", "blue\tgreen", "She said \"Wait!\"", "  over the reef  ", `Pier 6\7`}},
		{"catalog_part", "sku", []string{"A-14", `A\0\20`, `19" bezel`, "ID\t045", `R\D\`, `kit "B" + "C"`}},
		{"add_cell", "formula", []string{"=A1+B1", `=IF(A1,"x","y")`, "=SUM(\n A4:A9\n)", `=A1&"\n"&B1`, `=COUNTIF(B:B,"<>")`, "=UPPER(\"coast\")"}},
		{"remember_label", "label", []string{"amber", "one\r\ntwo", "red\n\nblue", "backslash \\", `literal \u000A`, "\tHigh \"tide\"\n"}},
	} {
		for i, v := range op.values {
			encoded := i%2 != 0
			request := solverRequest(op.name, op.key, v, encoded)
			calls = append(calls, solverCase{op.name, request, op.key, v, encoded})
		}
	}
	return calls
}

func solverRequest(name, key, value string, encoded bool) string {
	form := "a JSON object"
	if encoded {
		form = "a string containing the JSON-encoded arguments object"
	}
	return fmt.Sprintf("Return a JSON function call to %s. The call has two fields, name and arguments. The arguments field must be %s. Its only argument is the string %s. Preserve the following text exactly, excluding the boundary lines.\nBEGIN\n%s\nEND", name, form, key, value)
}

// Discard only an exact outer JSON fence. Still require a single strict
// call with the right types and the original string at each encoding layer.
func (c solverCase) unfenced(reply, verdict string) bool {
	if verdict == "correct" {
		return true
	}
	body, ok := strings.CutPrefix(reply, "```json\n")
	if !ok || verdict == "exhausted" {
		return false
	}
	body, ok = strings.CutSuffix(body, "\n```")
	return ok && c.score(body) == "correct"
}
