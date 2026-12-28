package jinja

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
)

// semanticsScript writes the golden this test reads, from Python's Jinja2 as
// transformers compiles a chat template. It is kept where Python is kept, on
// the machine that ran it and not in git: the golden is the data.
const semanticsScript = "scripts/python_golden_references/jinja_semantics.py"

func TestGenerationBlockRendersAssistantTurns(t *testing.T) {
	env := New()
	const src = "{% set reply = 'outside' %}{% for turn in turns | sort(attribute='position') %}assistant: {%- generation -%}" +
		"{% set reply = turn.message %}{{ reply }}{% if loop.last %}!{% endif %}<|im_end|>{%- endgeneration -%}{% endfor %}{{ reply }}{{ turns[0].message }}"
	turns := []any{
		map[string]any{"position": 10, "message": "third"},
		map[string]any{"position": 2, "message": "first"},
		map[string]any{"position": 2, "message": "second"},
	}
	got := testcheck.Must(env.Render(src, map[string]any{"turns": turns}))(t)
	if got != "assistant:first<|im_end|>assistant:second<|im_end|>assistant:third!<|im_end|>outsidethird" {
		t.Fatalf("unexpected rendered turns %q", got)
	}
	for _, malformed := range []string{
		"{% generation %}", "{% endgeneration %}", "{% generation x %}{% endgeneration %}",
		"{% generation %}{% endgeneration x %}", "{% generation %}{% if true %}{% endgeneration %}",
		"{{ [{}] | sort(attribute='position') }}", "{{ [] | sort(attribute='position', reverse=true) }}",
	} {
		if _, err := env.Render(malformed, nil); err == nil {
			t.Errorf("accepted %q", malformed)
		}
	}
}

// TestRendersAsPythonJinjaDoes holds the engine, construct by construct, to
// the language the templates it serves are written in: Python's Jinja2 in
// the environment transformers compiles a chat template in. Each case of
// testdata/semantics.json is one small template over the file's one context,
// read as a request's JSON reaches a template, and the text must be what
// Python renders, or the engine must refuse what Python raises on.
//
// The cases are the ones a chat template leans on: what None and a name that
// is not defined print as and test as, how a float is written, the order a
// mapping is walked in, Python's string methods with and without their
// arguments, tojson with each of its arguments, and how block tags eat the
// lines they stand on.
func TestRendersAsPythonJinjaDoes(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "semantics.json"))
	testcheck.NoError(t, err)
	var document struct {
		Context json.RawMessage `json:"context"`
		Cases   []struct {
			Name     string `json:"name"`
			Template string `json:"template"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &document); err != nil || len(document.Cases) == 0 {
		t.Fatalf("no case is on file: %v", err)
	}
	decoded := testcheck.Must(DecodeJSON(document.Context))(t)
	object, isObject := decoded.(*Dict)
	if !isObject {
		t.Fatal("the context is not an object")
	}
	context := map[string]any{}
	for _, name := range object.keys() {
		context[name], _ = object.get(name)
	}
	raw, err = os.ReadFile(filepath.Join("testdata", "semantics_golden.json"))
	if err != nil {
		t.Fatalf("%v; write the golden with %s", err, semanticsScript)
	}
	var golden struct {
		Renders []struct {
			Name  string `json:"name"`
			Text  string `json:"text"`
			Error string `json:"error"`
		} `json:"renders"`
	}
	if err := json.Unmarshal(raw, &golden); err != nil || len(golden.Renders) != len(document.Cases) {
		t.Fatalf("the golden holds %d renders for %d cases (%v); write it again with %s", len(golden.Renders), len(document.Cases), err, semanticsScript)
	}
	env := New()
	env.SetGlobal("raise_exception", func(args []any, _ map[string]any) (any, error) {
		return nil, errors.New(stringify(args[0]))
	})
	for index, testCase := range document.Cases {
		want := golden.Renders[index]
		if want.Name != testCase.Name {
			t.Fatalf("render %d is of %s and case %d is %s", index, want.Name, index, testCase.Name)
		}
		t.Run(testCase.Name, func(t *testing.T) {
			got, err := env.Render(testCase.Template, context)
			switch {
			case want.Error != "" && err == nil:
				t.Errorf("rendered %q where Python raises %s", got, want.Error)
			case want.Error == "" && err != nil:
				t.Errorf("refused where Python renders %q: %v", want.Text, err)
			case want.Error == "" && got != want.Text:
				t.Errorf("rendered\n%q\nwhere Python renders\n%q", got, want.Text)
			}
		})
	}
}

// TestDecodeJSONRefusesWhatIsNotOneValue holds the reader of a request's JSON
// to refusing what is not one value: nothing, a value cut short, and a value
// with another after it.
func TestDecodeJSONRefusesWhatIsNotOneValue(t *testing.T) {
	high := strconv.FormatUint(uint64(math.MaxInt)+1, 10)
	low := "-" + strconv.FormatUint(uint64(math.MaxInt)+2, 10)
	for _, text := range []string{high, low, `{"a":[` + high + `]}`, ``, `{"a": `, `[1, 2`, `{"a": 1} {"b": 2}`, `{1: 2}`} {
		if value, err := DecodeJSON([]byte(text)); err == nil {
			t.Errorf("%q was read as %v", text, value)
		}
	}
	valid := "{\"z\": [" + strconv.Itoa(math.MaxInt) + ", " + strconv.Itoa(math.MinInt) + ", null, 1.25], \"a\": true}"
	value := testcheck.Must(DecodeJSON([]byte(valid)))(t)
	got, err := filterToJSON(value, nil, nil)
	if err != nil || got != valid {
		t.Fatalf("ordered boundary round trip = %v, %v; want %s", got, err, valid)
	}

}

func TestRecipientFilters(t *testing.T) {
	env := New()
	for src, want := range map[string]string{
		"{{ ['b','B','a','b'] | unique(case_sensitive=true) | sort(case_sensitive=true) | join(', ') }}": "B, a, b",
		"{{ ['b','B','a','b'] | unique | join }}":                                                        "ba",
		"{{ ['z','A','a'] | sort | join }}":                                                              "Aaz",
		"{{ ['<|','<>'] | map('replace','<','&lt;') | join(' ') }}":                                      "&lt;| &lt;>",
		"{{ 'aaa' | replace('a','b',2) }}":                                                               "bba",
		"{{ 'λ' | replace('',':') }}":                                                                    ":λ:",
	} {
		if got := testcheck.Must(env.Render(src, nil))(t); got != want {
			t.Errorf("%s = %q want %q", src, got, want)
		}
	}
}
