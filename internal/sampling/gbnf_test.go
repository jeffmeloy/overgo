package sampling

import (
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// newGBNFGrammar binds source to token pieces as commands do, through a vocabulary of the pieces and EOS tokens that
// compiles it; an EOS token is permitted only where the grammar accepts.
func newGBNFGrammar(source, root string, tokenPieces [][]byte, eosTokens []int) (*GBNFGrammar, error) {
	vocabulary, err := NewGBNFVocabulary(tokenPieces, eosTokens, nil)
	if err != nil {
		return nil, err
	}
	return vocabulary.Compile(source, root, GBNFLazyOptions{})
}

func TestGBNFFileExamples(t *testing.T) {
	t.Parallel()
	for _, example := range []struct{ path, accepted, refused string }{
		{"testdata/boolean-object.gbnf", `{"ok": false}`, `{"ok": null}`},
		{"testdata/exact-there.gbnf", " there", "there"},
		{"testdata/im-start-token.gbnf", "<|im_start|>", "<|im_end|>"},
		{"testdata/lazy-hello.gbnf", ", I am", ", I was"},
	} {
		source := testcheck.Must(os.ReadFile(example.path))(t)
		pieces := bytePieces(example.accepted, example.refused, "")
		var names map[string]int
		if example.accepted == "<|im_start|>" {
			names = map[string]int{example.accepted: 0}
		}
		vocab := testcheck.Must(NewGBNFVocabulary(pieces, []int{2}, names))(t)
		grammar := testcheck.Must(vocab.Compile(string(source), "", GBNFLazyOptions{}))(t)
		if !gbnfAcceptsTokens(t, grammar, []int{0, 2}) || gbnfAcceptsTokens(t, grammar, []int{1, 2}) {
			t.Errorf("%s must admit %q and refuse %q", example.path, example.accepted, example.refused)
		}
	}
}

func TestGBNFLiteralsClassesGroupsAndRepetition(t *testing.T) {
	pieces := bytePieces("a", "b", "c", "1", "2", "3", "x", "", "a1", "12")
	grammar := testcheck.Must(newGBNFGrammar(`
root ::= ("a" | [b-c]) [0-9]{2,3}
`, "root", pieces, []int{7}))(t)
	for _, tokens := range [][]int{
		{0, 3, 4, 7},
		{1, 9, 7},
		{2, 3, 4, 5, 7},
		{8, 4, 7},
	} {
		if !gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("grammar rejected tokens %v", tokens)
		}
	}
	for _, tokens := range [][]int{
		{6},
		{0, 3, 7},
		{0, 3, 4, 5, 5, 7},
		{0, 3, 4, 6},
	} {
		if gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("grammar accepted invalid tokens %v", tokens)
		}
	}
}

func TestGBNFRightRecursiveBalancedInput(t *testing.T) {
	grammar := testcheck.Must(newGBNFGrammar(`
root ::= "(" root? ")"
`, "root", bytePieces("(", ")", "", "x", "()"), []int{2}))(t)
	for _, tokens := range [][]int{
		{0, 1, 2},
		{0, 0, 1, 1, 2},
		{4, 2},
	} {
		if !gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("balanced grammar rejected %v", tokens)
		}
	}
	for _, tokens := range [][]int{
		{0, 2},
		{0, 0, 1, 2},
		{3},
	} {
		if gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("balanced grammar accepted %v", tokens)
		}
	}
}

func TestGBNFUnicodeCanSpanByteTokens(t *testing.T) {
	grammar := testcheck.Must(newGBNFGrammar(
		`root ::= "€"`,
		"root",
		[][]byte{{0xE2}, {0x82}, {0xAC}, nil, {'x'}},
		[]int{3},
	))(t)
	state := testcheck.Must(grammar.initialState())(t)
	for _, token := range []int{0, 1, 2, 3} {
		var ok bool
		state, ok = advanced(t, grammar, state, token)
		if !ok {
			t.Fatalf("Unicode grammar rejected token %d", token)
		}
	}
	if !state.terminated {
		t.Fatal("Unicode grammar did not terminate on EOS")
	}
	state = testcheck.Must(grammar.initialState())(t)
	state, ok := advanced(t, grammar, state, 0)
	if !ok {
		t.Fatal("Unicode grammar rejected a valid leading byte")
	}
	if _, ok := advanced(t, grammar, state, 4); ok {
		t.Fatal("Unicode grammar accepted an invalid continuation")
	}
}

func TestGBNFNegatedClassWildcardAndEscapes(t *testing.T) {
	grammar := testcheck.Must(newGBNFGrammar(
		`root ::= [^a-c] . "\n" "\u20AC"`,
		"root",
		bytePieces("x", "a", "Z", "\n", "€", "", "xy"),
		[]int{5},
	))(t)
	if !gbnfAcceptsTokens(t, grammar, []int{0, 2, 3, 4, 5}) {
		t.Fatal("negated/wildcard grammar rejected valid input")
	}
	if gbnfAcceptsTokens(t, grammar, []int{1, 2, 3, 4, 5}) {
		t.Fatal("negated class accepted excluded input")
	}
}

func TestGBNFRejectsUndefinedLeftRecursiveAndMalformedRules(t *testing.T) {
	cases := []struct {
		source string
		want   string
	}{
		{`root ::= missing`, "undefined rule"},
		{`root ::= root "a" | "b"`, "left recursion"},
		{`root ::= "a"{3,2}`, "repetition"},
		{`root ::= [z-a]`, "reversed"},
		{`root ::= <[9]>`, "outside vocabulary"},
		{`other ::= "a"`, "root rule"},
	}
	for _, item := range cases {
		_, err := newGBNFGrammar(item.source, "root", bytePieces("a", ""), []int{1})
		if err == nil || !strings.Contains(err.Error(), item.want) {
			t.Fatalf("grammar %q error = %v, want %q", item.source, err, item.want)
		}
	}
}

func TestGBNFTokenTerminalsMatchPinnedUpstreamSemantics(t *testing.T) {
	pieces := make([][]byte, 32)
	for index := range pieces {
		pieces[index] = []byte("x")
	}
	pieces[31] = nil
	grammar := testcheck.Must(newGBNFGrammar(`
root ::= <[10]> content <[11]>
content ::= (!<[11]>)*
`, "root", pieces, []int{31}))(t)
	for _, tokens := range [][]int{
		{10, 11, 31},
		{10, 0, 11, 31},
		{10, 12, 13, 14, 11, 31},
	} {
		if !gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("token-terminal grammar rejected %v", tokens)
		}
	}
	for _, tokens := range [][]int{
		{10, 31},
		{11, 10, 31},
		{10, 11, 11, 31},
	} {
		if gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("token-terminal grammar accepted %v", tokens)
		}
	}
}

func TestGBNFNamedTokenTerminalResolution(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(
		bytePieces("<start>", "x", "<end>", ""),
		[]int{3},
		map[string]int{"<start>": 0, "<end>": 2},
	))(t)
	grammar := testcheck.Must(vocabulary.Compile(`root ::= <start> !<end> <end>`, "root", GBNFLazyOptions{}))(t)
	if !gbnfAcceptsTokens(t, grammar, []int{0, 1, 2, 3}) {
		t.Fatal("named token-terminal grammar rejected valid IDs")
	}
	if gbnfAcceptsTokens(t, grammar, []int{0, 2, 2, 3}) {
		t.Fatal("inverse named token terminal accepted its excluded ID")
	}
}

func TestLazyGBNFPatternReplaysOverlappingTokenPieces(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces("prefixJS", "ON:42", "", "unconstrained"), []int{2}, nil))(t)
	grammar := testcheck.Must(vocabulary.Compile(
		`root ::= "JSON:" [0-9]+`,
		"root",
		GBNFLazyOptions{
			Enabled:  true,
			Patterns: []string{`prefix(JSON:)`},
		},
	))(t)
	state := testcheck.Must(grammar.initialState())(t)
	if !state.awaitingTrigger {
		t.Fatal("lazy grammar did not begin in trigger-waiting state")
	}
	for _, token := range []int{0, 1} {
		var ok bool
		state, ok = advanced(t, grammar, state, token)
		if !ok {
			t.Fatalf("lazy grammar rejected buffered token %d", token)
		}
	}
	if state.awaitingTrigger || len(state.triggerBuffer) != 0 {
		t.Fatal("lazy grammar did not activate and clear its trigger buffer")
	}
	state, ok := advanced(t, grammar, state, 2)
	if !ok || !state.terminated {
		t.Fatal("activated lazy grammar did not accept EOS")
	}
}

func TestLazyGBNFECMAScriptTriggerFeatures(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name    string
		source  string
		pieces  []string
		pattern string
		tokens  []int
	}{
		{
			name:    "lookbehind",
			source:  `root ::= "JSON:" [0-9]+`,
			pieces:  []string{"prefix", "JSON:", "42", ""},
			pattern: `(?<=prefix)(JSON:)`,
			tokens:  []int{0, 1, 2, 3},
		},
		{
			name:    "lookahead",
			source:  `root ::= "JSON:" [0-9]+`,
			pieces:  []string{"prefixJSON:", "42", ""},
			pattern: `prefix((JSON:))(?=[0-9])`,
			tokens:  []int{0, 1, 2},
		},
		{
			name:    "backreference",
			source:  `root ::= "JSON:" "JSON:" [0-9]+`,
			pieces:  []string{"prefixJSON:", "JSON:42", ""},
			pattern: `prefix((JSON:))\2`,
			tokens:  []int{0, 1, 2},
		},
		{
			name:    "unicode-byte-offset",
			source:  `root ::= "JSON:" [0-9]+`,
			pieces:  []string{"πrefixJS", "ON:42", ""},
			pattern: `πrefix(JSON:)`,
			tokens:  []int{0, 1, 2},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces(test.pieces...), []int{len(test.pieces) - 1}, nil))(t)
			grammar := testcheck.Must(vocabulary.Compile(
				test.source,
				"root",
				GBNFLazyOptions{Enabled: true, Patterns: []string{test.pattern}},
			))(t)
			if !gbnfAcceptsTokens(t, grammar, test.tokens) {
				t.Fatal("ECMAScript trigger rejected valid sequence")
			}
		})
	}
}

func TestLazyGBNFTriggerResourceLimits(t *testing.T) {
	t.Parallel()
	small, err := NewGBNFVocabulary(bytePieces("a", ""), []int{1}, nil)
	testcheck.NoError(t, err)
	options := GBNFLazyOptions{Enabled: true, Patterns: []string{strings.Repeat("a", maxGBNFTriggerPatternBytes+1)}}
	if _, err := small.Compile(`root ::= "a"`, "root", options); err == nil {
		t.Fatalf("lazy grammar accepted oversized trigger options %+v", options)
	}

	large := testcheck.Must(NewGBNFVocabulary(bytePieces(strings.Repeat("x", maxGBNFSourceBytes), "y", ""), []int{2}, nil))(t)
	grammar := testcheck.Must(large.Compile(
		`root ::= "x"`,
		"root",
		GBNFLazyOptions{Enabled: true, Patterns: []string{"trigger"}},
	))(t)
	state := testcheck.Must(grammar.initialState())(t)
	state, ok := advanced(t, grammar, state, 0)
	if !ok {
		t.Fatal("lazy grammar rejected trigger buffer at limit")
	}
	if _, ok = advanced(t, grammar, state, 1); ok {
		t.Fatal("lazy grammar accepted trigger buffer above limit")
	}

	bounded := testcheck.Must(compileGBNFTriggerRegex(`(?:^){40000}`))(t)
	if _, _, err = bounded.findStart(nil); err == nil {
		t.Fatal("bounded trigger accepted excessive backtracking stack")
	}
	// A trigger that cannot be matched leaves the token's fate unknown: an error, never a refused token.
	unmatched := testcheck.Must(small.Compile(`root ::= "a"`, "root", GBNFLazyOptions{Enabled: true, Patterns: []string{`(?:^){40000}`}}))(t)
	if _, ok, err := unmatched.advanceToken(testcheck.Must(unmatched.initialState())(t), 0); err == nil {
		t.Fatalf("a trigger past its matching bound answered the token %t without an error", ok)
	}
}

func TestLazyGBNFTokenTriggerIsIncludedInGrammar(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces("free", "other", "<trigger>", "x", ""), []int{4}, nil))(t)
	grammar := testcheck.Must(vocabulary.Compile(
		`root ::= <[2]> "x"`,
		"root",
		GBNFLazyOptions{Enabled: true, Tokens: []int{2}},
	))(t)
	if !gbnfAcceptsTokens(t, grammar, []int{0, 1, 2, 3, 4}) {
		t.Fatal("token-triggered lazy grammar rejected valid sequence")
	}
	if gbnfAcceptsTokens(t, grammar, []int{0, 2, 1, 4}) {
		t.Fatal("token-triggered lazy grammar accepted invalid constrained suffix")
	}
}

// TestGreedyGrammarSamplerChoosesThePipelinesToken holds a greedy sampler that
// carries a grammar to the token the full candidate pipeline chooses: the
// argmax of what the grammar allows, every token while a lazy grammar waits
// for its trigger and the grammar's own once it has fired. A neutral bias
// keeps the reference sampler on the pipeline; over random logits, through a
// sequence that fires the trigger, the two choose alike at every step.
func TestGreedyGrammarSamplerChoosesThePipelinesToken(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces("free", "other", "<trigger>", "x", "y", ""), []int{5}, nil))(t)
	const steps = 64
	for name, lazy := range map[string]GBNFLazyOptions{
		"strict": {},
		"lazy":   {Enabled: true, Tokens: []int{2}},
	} {
		grammar := testcheck.Must(vocabulary.Compile(`root ::= <[2]> [xy]+`, "root", lazy))(t)
		greedy := testcheck.Must(New(Config{GBNF: grammar}))(t)
		pipeline := testcheck.Must(New(Config{GBNF: grammar, LogitBiases: []LogitBias{{Token: 0, Bias: 0}}}))(t)
		source := rand.New(rand.NewPCG(steps, uint64(len(name))))
		for step := range steps {
			logits := make([]float32, len(vocabulary.pieces))
			for index := range logits {
				logits[index] = source.Float32()
			}
			// The end never outweighs a word, so the grammar never closes.
			logits[len(logits)-1] = -1
			// The fourth step's trigger token outweighs every other, so a lazy grammar fires there.
			if step == 3 {
				logits[2] = 2
			}
			got, gotErr := greedy.Sample(logits)
			want, wantErr := pipeline.Sample(logits)
			if gotErr != nil || wantErr != nil || got != want {
				t.Fatalf("%s step %d: greedy chose %d (%v), the pipeline %d (%v)", name, step, got, gotErr, want, wantErr)
			}
		}
	}
}

// TestGreedyUntilTrigger: a greedy sampler with a lazy grammar decodes greedily until a token it accepts triggers the
// grammar, and never with a strict grammar or a temperature.
func TestGreedyUntilTrigger(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces("free", "other", "<trigger>", "x", ""), []int{4}, nil))(t)
	compile := func(lazy GBNFLazyOptions) *GBNFGrammar {
		grammar := testcheck.Must(vocabulary.Compile(`root ::= <[2]> "x"`, "root", lazy))(t)
		return grammar
	}
	lazy := compile(GBNFLazyOptions{Enabled: true, Tokens: []int{2}})
	sampler := testcheck.Must(New(Config{GBNF: lazy}))(t)
	if !sampler.GreedyUntilTrigger() || sampler.IsRawGreedy() {
		t.Fatal("a greedy sampler awaiting its grammar's trigger does not decode greedily")
	}
	for _, token := range []int{0, 1} {
		if err := sampler.AcceptToken(token); err != nil || !sampler.GreedyUntilTrigger() {
			t.Fatalf("token %d before the trigger ended greedy decoding (%v)", token, err)
		}
	}
	if err := sampler.AcceptToken(2); err != nil || sampler.GreedyUntilTrigger() {
		t.Fatalf("the trigger left greedy decoding on (%v)", err)
	}
	for name, config := range map[string]Config{
		"strict":      {GBNF: compile(GBNFLazyOptions{})},
		"temperature": {GBNF: lazy, Temperature: 0.7},
		"none":        {},
	} {
		sampler := testcheck.Must(New(config))(t)
		if sampler.GreedyUntilTrigger() {
			t.Fatalf("%s: the sampler decodes greedily until a trigger", name)
		}
	}
}

func TestLazyGBNFRequiresValidTriggers(t *testing.T) {
	t.Parallel()
	vocabulary := testcheck.Must(NewGBNFVocabulary(bytePieces("a", ""), []int{1}, nil))(t)
	for _, options := range []GBNFLazyOptions{
		{Enabled: true},
		{Enabled: true, Patterns: []string{"("}},
		{Enabled: true, Tokens: []int{9}},
	} {
		if _, err := vocabulary.Compile(`root ::= "a"`, "root", options); err == nil {
			t.Fatalf("lazy grammar accepted invalid options %+v", options)
		}
	}
}

func TestGBNFCommentsMultilineGroupsAndNamedRoot(t *testing.T) {
	grammar := testcheck.Must(newGBNFGrammar(`
# leading comment
value ::= (
  "yes" # first choice
  | "no"
)
`, "value", bytePieces("yes", "no", "", "maybe"), []int{2}))(t)
	if !gbnfAcceptsTokens(t, grammar, []int{0, 2}) ||
		!gbnfAcceptsTokens(t, grammar, []int{1, 2}) ||
		gbnfAcceptsTokens(t, grammar, []int{3}) {
		t.Fatal("multiline named-root grammar behavior differs")
	}
}

func TestGBNFMatchesPinnedUpstreamIntegrationCorpus(t *testing.T) {
	assertGBNFCorpus(
		t,
		`
root ::= expr
expr ::= term ("+" term)*
term ::= number
number ::= [0-9]+
`,
		[]string{"42", "1+2+3+4+5", "123+456"},
		[]string{"+", "/ 3", "1+2+3+4+5+", "12a45"},
	)
	assertGBNFCorpus(
		t,
		`
root ::= expression
expression ::= term ws (("+"|"-") ws term)*
term ::= factor ws (("*"|"/") ws factor)*
factor ::= number | variable | "(" expression ")" | function-call
number ::= [0-9]+
variable ::= [a-zA-Z_][a-zA-Z0-9_]*
function-call ::= variable ws "(" (expression ("," ws expression)*)? ")"
ws ::= [ \t\n\r]?
`,
		[]string{
			"42", "x", "x+10", "(a+b)*(c-d)", "func()",
			"func(x,y+2)", "f(g(x), h(y, z))",
		},
		[]string{
			"+", "/ 3x", "x + + y", "func(,)", "func(x y)",
			"(a + b", "x + y)", "42 +",
		},
	)
	assertGBNFCorpus(
		t,
		`root ::= ("0x" [A-F0-9]{2} " "?){3,5}`,
		[]string{"0xFF 0x12 0xAB", "0xFF 0x12 0xAB 0x00 0x00"},
		[]string{"", "0xFF", "0xFF 0x12", "0xFF 0x12 0xAB 0x00 0x00 0x00"},
	)
	// nullable nested repetition is upstream regression case; has
	// epsilon cycle but does not grow parser stack
	assertGBNFCorpus(
		t,
		`root ::= ( [x]* )*`,
		[]string{"", "x", "xx"},
		[]string{"y", "yy"},
	)
}

func bytePieces(values ...string) [][]byte {
	result := make([][]byte, len(values))
	for index, value := range values {
		result[index] = []byte(value)
	}
	return result
}

func assertGBNFCorpus(
	t *testing.T,
	source string,
	passing, failing []string,
) {
	t.Helper()
	pieces := make([][]byte, 0, len(passing)+len(failing)+1)
	tokenFor := make(map[string]int)
	for _, value := range append(append([]string(nil), passing...), failing...) {
		if value == "" {
			continue
		}
		if _, exists := tokenFor[value]; exists {
			continue
		}
		tokenFor[value] = len(pieces)
		pieces = append(pieces, []byte(value))
	}
	eos := len(pieces)
	pieces = append(pieces, nil)
	grammar := testcheck.Must(newGBNFGrammar(source, "root", pieces, []int{eos}))(t)
	for _, value := range passing {
		tokens := []int{eos}
		if value != "" {
			tokens = []int{tokenFor[value], eos}
		}
		if !gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("pinned upstream corpus rejected valid string %q", value)
		}
	}
	for _, value := range failing {
		tokens := []int{eos}
		if value != "" {
			tokens = []int{tokenFor[value], eos}
		}
		if gbnfAcceptsTokens(t, grammar, tokens) {
			t.Fatalf("pinned upstream corpus accepted invalid string %q", value)
		}
	}
}

func gbnfAcceptsTokens(t *testing.T, grammar *GBNFGrammar, tokens []int) bool {
	t.Helper()
	state := testcheck.Must(grammar.initialState())(t)
	for _, token := range tokens {
		next, ok := advanced(t, grammar, state, token)
		if !ok {
			return false
		}
		state = next
	}
	return state.terminated
}

// advanced advances state by token, failing the test where the grammar cannot say.
func advanced(t *testing.T, grammar *GBNFGrammar, state gbnfState, token int) (gbnfState, bool) {
	t.Helper()
	next, ok, err := grammar.advanceToken(state, token)
	if err != nil {
		t.Fatalf("token %d: %v", token, err)
	}
	return next, ok
}
