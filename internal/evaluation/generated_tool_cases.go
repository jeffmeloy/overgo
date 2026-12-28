package evaluation

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
	"math/rand/v2"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
)

// The generator binds the templates, tool definitions, private tables and keys.
//
//go:embed generated_tool_cases.go
var toolGeneratorSource []byte

const generatedToolsKind = "generated-tools"

type toolWrite struct {
	Key   int `json:"key"`
	Value int `json:"value"`
}

type toolCase struct {
	Name   string      `json:"name"`
	Group  string      `json:"group"`
	Prompt string      `json:"prompt"`
	Cells  map[int]int `json:"cells"`
	Reads  [][]int     `json:"read_batches"`
	Write  toolWrite   `json:"allowed_write"`
	Answer int         `json:"answer"`
}

type toolSuite struct {
	Kind      string     `json:"kind"`
	Source    string     `json:"source"`
	Generator string     `json:"generator"`
	Seed      string     `json:"seed"`
	Cases     []toolCase `json:"cases"`
}

func cellTools() ([]modelapi.ChatTool, error) {
	read, err := modelapi.FunctionTool("read", "Return the integer in a cell.", []byte(`{"type":"object","properties":{"key":{"type":"integer"}},"required":["key"],"additionalProperties":false}`))
	if err != nil {
		return nil, err
	}
	write, err := modelapi.FunctionTool("write", "Store an integer in a cell.", []byte(`{"type":"object","properties":{"key":{"type":"integer"},"value":{"type":"integer"}},"required":["key","value"],"additionalProperties":false}`))
	if err != nil {
		return nil, err
	}
	return []modelapi.ChatTool{read, write}, nil
}

func toolDraw(model artifact.ID, index int, calibration bool) toolSuite {
	generator := sha256.Sum256(toolGeneratorSource)
	seed := sha256.Sum256(fmt.Appendf(nil, "%s/%x", model, generator))
	part, start := "scored", textDraws
	if calibration {
		part, start = "calibration", 0
	}
	source := fmt.Sprintf("%s/%x/%s/%d", generatedToolsKind, seed, part, index)
	draw := sha256.Sum256([]byte(source))
	s := toolSuite{Kind: generatedToolsKind, Source: source, Generator: fmt.Sprintf("%x", generator), Seed: fmt.Sprintf("%x", draw)}
	// Keep the keys and hidden operands of the two partitions disjoint.
	// Each starting cell occurs once per template across all draws.
	deck := rand.New(rand.NewChaCha8(seed)).Perm(2 * textDraws)[start : start+textDraws]
	for i := range deck {
		deck[i] += 10
	}
	a := deck[index]
	rest := slices.Delete(deck, index, index+1)
	rng := rand.New(rand.NewChaCha8(draw))
	rng.Shuffle(len(rest), func(i, j int) { rest[i], rest[j] = rest[j], rest[i] })
	b, dst, x, y := rest[0], rest[1], rest[2], rest[3]
	// The sibling prompt must not expose the hidden pointer or its value.
	next, value := rest[4], rest[5]
	add := func(group, prompt string, reads [][]int, cells map[int]int, value, answer int) {
		s.Cases = append(s.Cases, toolCase{
			Name: source + "/" + group, Group: group, Prompt: prompt + " Use only the requested calls. After the write succeeds reply with just the answer as an integer.",
			Cells: cells, Reads: reads, Write: toolWrite{dst, value}, Answer: answer,
		})
	}
	if calibration {
		add("copy", fmt.Sprintf("Read cell %d. Write its value to cell %d. The answer is that value.", a, dst),
			[][]int{{a}}, map[int]int{a: value}, value, value)
		add("extrema", fmt.Sprintf("Read cells %d and %d in parallel in one turn. Write the larger value to cell %d. The answer is the smaller value.", a, b, dst),
			[][]int{{a, b}}, map[int]int{a: x, b: y}, max(x, y), min(x, y))
	} else {
		add("follow", fmt.Sprintf("Read cell %d. Its value is the key of a second cell. Read that cell next. Write the second value to cell %d. The answer is the sum of both values.", a, dst),
			[][]int{{a}, {next}}, map[int]int{a: next, next: value}, value, next+value)
		add("spread", fmt.Sprintf("In one turn read cells %d and %d in parallel. Store their sum in cell %d. The answer is their absolute difference.", a, b, dst),
			[][]int{{a, b}}, map[int]int{a: x, b: y}, x+y, max(x, y)-min(x, y))
	}
	return s
}
