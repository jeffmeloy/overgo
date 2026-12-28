package mediacapability

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/seriesforecast"
	"overgo/internal/testcheck"
	"overgo/internal/vitencoder"
)

// TestAForecastIsARequestAPageCanMake holds the catalog to listing a forecasting model as one a page can run
// (page-data/forecast). Its request is its series, a list of numbers and no object of fields, so it had no page
// request and was listed with the reason a page could not run it. It is now one control, a list of numbers that says
// it is the whole request, which the server takes out of the object a page sends, so the model is given the list it
// was given before; and its output, a list of numbers, is published as the JSON its stage stored, the same artifact,
// where it had been refused as no media a page shows.
func TestAForecastIsARequestAPageCanMake(t *testing.T) {
	t.Parallel()
	controls, refusal := Controls(modelrecipe.ModuleForecastSeries, "")
	if refusal != "" || len(controls) != 1 {
		t.Fatalf("the forecast's controls are %+v with the refusal %q, want one control and none", controls, refusal)
	}
	series := controls[0]
	if series.Name != "series" || series.Type != ControlList || series.Item == nil || series.Item.Type != ControlNumber || !series.Required || !series.Whole {
		t.Fatalf("the forecast's control is %+v, want a required list of numbers named series that is the whole request", series)
	}
	forecast := seriesforecast.Forecast{1.5, 2, -3}
	content, stored := testcheck.Must(OutputContent(forecast))(t), testcheck.Must(forecast.Content())(t)
	if string(content.Data) != "[1.5,2,-3]" || content.Descriptor != stored.Descriptor || content.Descriptor.MediaType != artifact.JSONMediaType {
		t.Fatalf("a forecast is published as %q under %+v, want its JSON list under what its stage stored, %+v", content.Data, content.Descriptor, stored.Descriptor)
	}
	// An image embedding keeps its own contract even for the same values.
	embedding := vitencoder.Embedding(forecast)
	encoded := testcheck.Must(OutputContent(embedding))(t)
	if encoded.Descriptor != testcheck.Must(embedding.Content())(t).Descriptor || encoded.Descriptor.Schema == stored.Descriptor.Schema {
		t.Fatalf("embedding published as %+v", encoded.Descriptor)
	}
	if _, err := OutputContent([]float32{1.5, 2, -3}); err == nil {
		t.Fatal("a bare list of numbers was published as a forecast")
	}
}
