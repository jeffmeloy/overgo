package server

import (
	"encoding/json"
	"strings"
	"testing"
)

// TestAWholeRequestIsItsControlsValue holds what the server gives an executor whose request is one value
// (page-data/forecast, a forecast's series). A page sends its controls as an object, and the control that is the
// whole request is taken out of it, so the model is given the list it took before a page could make the request; a
// request that is no object is passed on as it came, the form a caller that knows the model's own request sends; an
// object that holds anything beside the control, or not the control, or that does not decode, is refused with why;
// and a capability with no such control is given its request as sent.
func TestAWholeRequestIsItsControlsValue(t *testing.T) {
	t.Parallel()
	whole := []workflowControl{{Name: "series", Type: workflowControlList, Item: &workflowControl{Name: "series", Type: workflowControlNumber}, Whole: true}}
	fields := []workflowControl{{Name: "prompt", Type: workflowControlText}}
	for _, run := range []struct {
		name     string
		controls []workflowControl
		input    string
		want     string
		refused  string
	}{
		{"a page's object", whole, `{"series":[1,2,3]}`, `[1,2,3]`, ""},
		{"the model's own request", whole, `[1,2,3]`, `[1,2,3]`, ""},
		{"an object with another field", whole, `{"series":[1],"horizon":4}`, "", "its series and nothing else"},
		{"an object without the control", whole, `{"horizon":4}`, "", "its series and nothing else"},
		{"an object that does not decode", whole, `{"series":[1,2`, "", "the request's controls: unexpected end of JSON input"},
		{"a capability of fields", fields, `{"prompt":"a harbour"}`, `{"prompt":"a harbour"}`, ""},
	} {
		given, err := wholeRequest(run.controls, json.RawMessage(run.input))
		if run.refused != "" {
			if err == nil || !strings.Contains(err.Error(), run.refused) {
				t.Errorf("%s: %s was given as %s with %v, want it refused saying %q", run.name, run.input, given, err, run.refused)
			}
			continue
		}
		if err != nil || string(given) != run.want {
			t.Errorf("%s: %s was given as %s with %v, want %s", run.name, run.input, given, err, run.want)
		}
	}
}
