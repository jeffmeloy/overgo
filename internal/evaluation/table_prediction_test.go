package evaluation

import (
	"errors"
	"maps"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// firstColumnModel classes each row asked about by its first column, and keeps what it was shown.
type firstColumnModel struct {
	textOnlyRuntime
	labels      [][]int
	rows        []int
	categorical []int
	short       bool
	fails       bool
}

func (m *firstColumnModel) PredictClasses(rows [][]float32, labels, categorical []int) ([]int, error) {
	if m.fails {
		return nil, errors.New("the table cannot be predicted")
	}
	m.labels, m.rows, m.categorical = append(m.labels, labels), append(m.rows, len(rows)), categorical
	var classes []int
	for _, row := range rows[len(labels):] {
		classes = append(classes, int(row[0]))
	}
	if m.short {
		return classes[1:], nil
	}
	return classes, nil
}

// tableFixture is a table of two labelled rows and three rows asked about in two requests.
func tableFixture() TablePredictionSuite {
	row := func(class int, columns ...float32) TableRow { return TableRow{Columns: columns, Class: class} }
	return TablePredictionSuite{Kind: TablePredictionKind, Schema: "fixture/v1", Source: "fixture", Categorical: []int{1}, Context: []TableRow{row(0, 0, 5), row(1, 1, 6)},
		Cases: []TablePredictionCase{{Name: "a/0", Group: "a", TableRow: row(0, 0, 7)}, {Name: "a/1", Group: "a", TableRow: row(1, 0, 7)}, {Name: "b/0", Group: "b", TableRow: row(1, 1, 8)}}}
}

// TestTablePredictionCountsEveryRowAndHidesItsClass holds a tabular model's reading to the rows asked about: each
// request gives the model the context, its classes and the request's rows, and none of their classes; every row is a
// case of the share; and the report splits the share by class, so always answering one class is seen. The rows asked
// after another context are another dataset, and each case's outcome is read back by its name. The credit-g suite asks
// each held-out row of its requests once after the one context they show.
func TestTablePredictionCountsEveryRowAndHidesItsClass(t *testing.T) {
	t.Parallel()
	model := &firstColumnModel{}
	campaign, store := fixtureCampaign(t, "table", model)
	suite := tableFixture()
	compiled := campaignSuite(t, campaign, suite)
	result := testcheck.Must(campaign.Evaluate(t.Context(), compiled))(t)
	if !slices.Equal(model.rows, []int{4, 3}) || !slices.Equal(model.categorical, suite.Categorical) {
		t.Errorf("the model was given %v rows with categorical columns %v, want the two labelled rows before each request's own", model.rows, model.categorical)
	}
	for _, labels := range model.labels {
		if !slices.Equal(labels, []int{0, 1}) {
			t.Errorf("the model was given the classes %v, want the labelled rows' alone", labels)
		}
	}
	report := testcheck.Must(artifact.RequireJSON[tablePredictionReport](t.Context(), store, tablePredictionReportContract, result.Report))(t)
	if want := []classCount{{Class: 0, Asked: 1, Right: 1}, {Class: 1, Asked: 2, Right: 1}}; !slices.Equal(report.Classes, want) || report.Accuracy != 2.0/3.0 || len(report.Observations) != len(suite.Cases) {
		t.Errorf("the report reads %v of %d rows by class %+v, want two of three and %+v", report.Accuracy, len(report.Observations), report.Classes, want)
	}
	record := testcheck.Must(runrecord.RequireEvaluation(t.Context(), store, result.Evaluation))(t)
	if len(record.Metrics) != 1 || record.Metrics[0].Name != "accuracy" || record.Metrics[0].Value != report.Accuracy || compiled.Descriptor().Cases != uint64(len(suite.Cases)) {
		t.Errorf("the record keeps %+v over %d cases", record.Metrics, compiled.Descriptor().Cases)
	}
	if outcomes := testcheck.Must(CaseOutcomes(t.Context(), store, result.Evaluation))(t); !maps.Equal(outcomes, map[string]bool{"a/0": true, "a/1": false, "b/0": true}) {
		t.Errorf("the outcomes read back as %v", outcomes)
	}
	other := tableFixture()
	other.Context[0].Columns[1]++
	if moved := campaignSuite(t, campaign, other); moved.Descriptor().Dataset == compiled.Descriptor().Dataset {
		t.Error("the same rows after another context are the same dataset")
	}

	model.short = true
	if _, err := campaign.Evaluate(t.Context(), campaignSuite(t, campaign, other)); err == nil {
		t.Error("a model that left a row unclassed was scored")
	}
	model.short, model.fails = false, true
	if _, err := campaign.Evaluate(t.Context(), campaignSuite(t, campaign, other)); err == nil {
		t.Error("a model that failed was scored")
	}
	textOnly, _ := fixtureCampaign(t, "no table", textOnlyRuntime{})
	if _, err := textOnly.Evaluate(t.Context(), campaignSuite(t, textOnly, suite)); err == nil {
		t.Error("a model that predicts no table was scored")
	}

	for name, change := range map[string]func(*TablePredictionSuite){
		"no context":                     func(s *TablePredictionSuite) { s.Context = nil },
		"no row asked about":             func(s *TablePredictionSuite) { s.Cases = nil },
		"a row of another width":         func(s *TablePredictionSuite) { s.Cases[0].Columns = []float32{1} },
		"a context row of another width": func(s *TablePredictionSuite) { s.Context[1].Columns = []float32{1} },
		"a class no context row shows":   func(s *TablePredictionSuite) { s.Cases[0].Class = 2 },
		"a row asked twice":              func(s *TablePredictionSuite) { s.Cases[1].Name = s.Cases[0].Name },
		"a request split in two": func(s *TablePredictionSuite) {
			s.Cases = append(s.Cases, TablePredictionCase{Name: "a/2", Group: "a", TableRow: s.Cases[0].TableRow})
		},
		"a row of no request":            func(s *TablePredictionSuite) { s.Cases[2].Group = "" },
		"a categorical column not there": func(s *TablePredictionSuite) { s.Categorical = []int{2} },
	} {
		refused := tableFixture()
		change(&refused)
		if _, err := compileTablePrediction(refused); err == nil {
			t.Errorf("a suite with %s compiled", name)
		}
	}

	table := creditGFixture()
	built := testcheck.Must(BuildCreditGPrediction(table))(t)
	_, queries, err := creditGSplit(table[3].Cells)
	testcheck.NoError(t, err)
	if len(built.Cases) != creditGRequests*(creditGBadRows+creditGGoodRows) || len(built.Context)+len(built.Cases) != len(table[0].Cells) {
		t.Fatalf("the credit-g suite asks %d rows after %d, want every held-out row of its %d requests after the rest", len(built.Cases), len(built.Context), creditGRequests)
	}
	for index, asked := range built.Cases {
		source := queries[index/len(queries[0])][index%len(queries[0])]
		if float64(asked.Class) != creditGClassOf(table, source) {
			t.Fatalf("case %s has class %d, and source row %d has %v", asked.Name, asked.Class, source, creditGClassOf(table, source))
		}
	}
}
