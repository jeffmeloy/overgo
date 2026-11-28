package mediacapability

import (
	"strings"
	"testing"

	"overgo/internal/modelrecipe"
	"overgo/internal/testcheck"
)

// TestAForecastIsARequestAPageCanMake holds the catalog to listing a forecasting model as one a page can run
// (page-data/forecast). Its request is its series, a list of numbers and no object of fields, so it had no page
// request and was listed with the reason a page could not run it. It is now one control, a list of numbers that says
// it is the whole request, which the server takes out of the object a page sends, so the model is given the list it
// was given before; and its output, a list of numbers, is published as the text of its JSON, where it had been
// refused as no media a page shows.
func TestAForecastIsARequestAPageCanMake(t *testing.T) {
	t.Parallel()
	controls, refusal := Controls(modelrecipe.ModuleForecastSeries, "")
	if refusal != "" || len(controls) != 1 {
		t.Fatalf("the forecast's controls are %+v with the refusal %q, want one control and none", controls, refusal)
	}
	series := controls[0]
	if series.Name != "series" || series.Type != ControlList || series.Item == nil || series.Item.Type != ControlNumber || !series.Required || !series.Whole || !series.Entire() {
		t.Fatalf("the forecast's control is %+v, want a required list of numbers named series that is the whole request", series)
	}
	content := testcheck.Must(OutputContent([]float32{1.5, 2, -3}))(t)
	if string(content.Data) != "[1.5,2,-3]" || !strings.HasPrefix(content.Descriptor.MediaType, "text/") {
		t.Fatalf("a forecast is published as %q of type %s, want the text of its JSON list", content.Data, content.Descriptor.MediaType)
	}
}
