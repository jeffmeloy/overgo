package mediacapability

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
)

// TestATableModelIsARequestAPageCanMake holds the catalog to listing a table model as one a page can run
// (page-data/table). Its request was in none of the catalog's page requests and its lists were not declared as lists
// a page sets, so it was listed with the reason a page could not run it. Its controls are now the request's own
// fields under their own names, the request a caller sends left as it was: the ones a page types first, so a form's
// typed fields stand together, then its lists, the cells and the answers each a list of numbers and the columns of
// categories a list of whole numbers; with the model's folder its task is a choice among the heads the model holds.
// Its output, the predictions with their count and width, is published as the text of its JSON.
func TestATableModelIsARequestAPageCanMake(t *testing.T) {
	t.Parallel()
	controls, refusal := Controls(modelrecipe.ModuleTabularPredict, t.TempDir())
	if refusal != "" {
		t.Fatalf("the table model is listed with the reason %q, want none", refusal)
	}
	kinds := make([]media.ControlType, len(controls))
	for index, control := range controls {
		kinds[index] = media.ControlType(control.Name+":") + control.Type
		if control.Item != nil {
			kinds[index] += " of " + control.Item.Type
		}
	}
	want := []media.ControlType{"task:" + ControlText, "rows:" + ControlInteger, "cols:" + ControlInteger, "train_rows:" + ControlInteger,
		"x:" + ControlList + " of " + ControlNumber, "y:" + ControlList + " of " + ControlNumber, "categorical_columns:" + ControlList + " of " + ControlInteger}
	if !slices.Equal(kinds, want) {
		t.Fatalf("the table model's controls are %q, want %q", kinds, want)
	}
	if task := controls[0]; !slices.Equal(task.Choices, tabularicl.Tasks()) || !task.Required {
		t.Fatalf("the task control is %+v, want it required with the choices %q", task, tabularicl.Tasks())
	}
	if optional := controls[len(controls)-1]; optional.Required {
		t.Fatalf("the columns of categories are required, and a request may leave them out: %+v", optional)
	}
	prediction := tabularicl.Prediction{Values: []float32{.25, .75}, Rows: 1, OutDim: 2}
	content, stored := testcheck.Must(OutputContent(prediction))(t), testcheck.Must(prediction.Content())(t)
	if string(content.Data) != `{"predictions":[0.25,0.75],"rows":1,"output_dim":2}` || content.Descriptor != stored.Descriptor || content.Descriptor.MediaType != artifact.JSONMediaType {
		t.Fatalf("a prediction is published as %q under %+v, want its JSON under what its stage stored, %+v", content.Data, content.Descriptor, stored.Descriptor)
	}
}
