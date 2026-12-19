package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/artifact"
)

const (
	// TablePredictionKind names the suite whose cases ask a tabular model for the class of one row each, after the
	// labelled rows of one table.
	TablePredictionKind         = "table-prediction"
	tablePredictionMediaType    = "application/vnd.overgo.table-prediction-dataset+json"
	tablePredictionSchema       = "overgo/table-prediction-dataset/v1"
	tablePredictionSplitMedia   = "application/vnd.overgo.table-prediction-split+json"
	tablePredictionSplitSchema  = "overgo/table-prediction-split/v1"
	tablePredictionReportMedia  = "application/vnd.overgo.table-prediction-report+json"
	tablePredictionReportSchema = "overgo/table-prediction-report/v1"
	// creditGSource names the credit-g rows a suite asks about.
	creditGSource = "beyondarena/credit-g"
)

var (
	tablePredictionDatasetContract = artifact.DocumentContract{
		Kind: artifact.KindDataset, MediaType: tablePredictionMediaType, Schema: tablePredictionSchema,
	}
	tablePredictionSplitContract = artifact.DocumentContract{
		Kind: artifact.KindDatasetShard, MediaType: tablePredictionSplitMedia, Schema: tablePredictionSplitSchema,
	}
	tablePredictionReportContract = artifact.DocumentContract{
		Kind: artifact.KindEvaluation, MediaType: tablePredictionReportMedia, Schema: tablePredictionReportSchema,
	}
)

// tablePredictor is what a tabular model offers a suite: the class of each row after the labelled ones. It is given the
// labelled rows' classes alone, so no row asked about reaches it with its own.
type tablePredictor interface {
	PredictClasses(rows [][]float32, labels []int, categorical []int) ([]int, error)
}

// TableRow is one row of a table, its columns in order, and its class.
type TableRow struct {
	Columns []float32 `json:"columns"`
	Class   int       `json:"class"`
}

// TablePredictionCase asks the class of one row. Group is the request it is asked in: the rows of one group are given to
// the model together, after the context.
type TablePredictionCase struct {
	Name  string `json:"name"`
	Group string `json:"group"`
	TableRow
}

// TablePredictionSuite is a table: its context, the labelled rows every request shows, the columns that hold categories,
// and the rows asked about.
type TablePredictionSuite struct {
	Kind        string                `json:"kind"`
	Schema      string                `json:"schema"`
	Source      string                `json:"source"`
	Categorical []int                 `json:"categorical_columns"`
	Context     []TableRow            `json:"context"`
	Cases       []TablePredictionCase `json:"cases"`
}

// table is what the suite's dataset identity counts: the rows asked about with the context they are asked after, since
// the same rows after other context are another measurement.
func (suite TablePredictionSuite) table() any {
	return struct {
		Categorical []int                 `json:"categorical_columns"`
		Context     []TableRow            `json:"context"`
		Cases       []TablePredictionCase `json:"cases"`
	}{suite.Categorical, suite.Context, suite.Cases}
}

type tablePredictionPlan struct {
	identity artifact.ID
	dataset  artifact.ID
	split    artifact.ID
	suite    TablePredictionSuite
}

type tablePredictionObservation struct {
	Name      string `json:"name"`
	Predicted int    `json:"predicted"`
	Accepted  bool   `json:"accepted"`
}

// classCount is how many rows of one class were asked about and how many of them were given it.
type classCount struct {
	Class int    `json:"class"`
	Asked uint64 `json:"asked"`
	Right uint64 `json:"right"`
}

type tablePredictionReport struct {
	ID           artifact.ID                  `json:"-"`
	Version      uint16                       `json:"version"`
	Plan         artifact.ID                  `json:"plan"`
	Dataset      artifact.ID                  `json:"dataset"`
	Observations []tablePredictionObservation `json:"observations"`
	// Classes splits the accuracy by the class asked about, so a model that answers the commonest class is seen to.
	Classes  []classCount `json:"classes"`
	Accuracy float64      `json:"accuracy"`
}

// compileTablePrediction validates and identifies the suite.
func compileTablePrediction(suite TablePredictionSuite) (tablePredictionPlan, error) {
	refuse := func(format string, args ...any) (tablePredictionPlan, error) {
		return tablePredictionPlan{}, fmt.Errorf("evaluation: table-prediction suite "+format, args...)
	}
	if suite.Kind != TablePredictionKind || strings.TrimSpace(suite.Schema) == "" || strings.TrimSpace(suite.Source) == "" || len(suite.Context) == 0 || len(suite.Cases) == 0 {
		return refuse("names no source, no context or no row to ask about")
	}
	columns, shown := len(suite.Context[0].Columns), map[int]bool{}
	malformed := func(row TableRow) bool {
		return len(row.Columns) != columns || columns == 0 || row.Class < 0 || !finiteValues(row.Columns)
	}
	for index, row := range suite.Context {
		if malformed(row) {
			return refuse("holds context row %d of another width, with no class or with no finite value", index)
		}
		shown[row.Class] = true
	}
	for index, column := range suite.Categorical {
		if column < 0 || column >= columns || index > 0 && column <= suite.Categorical[index-1] {
			return refuse("names categorical column %d, outside its %d columns, twice or out of order", column, columns)
		}
	}
	names, groups := map[string]bool{}, map[string]bool{}
	for index, asked := range suite.Cases {
		if strings.TrimSpace(asked.Name) == "" || names[asked.Name] || malformed(asked.TableRow) || !shown[asked.Class] {
			return refuse("asks case %d %q unnamed, twice, of another width or of a class no context row shows", index, asked.Name)
		}
		names[asked.Name] = true
		if index == 0 || suite.Cases[index-1].Group != asked.Group {
			if strings.TrimSpace(asked.Group) == "" || groups[asked.Group] {
				return refuse("asks case %q in no request, or splits its request", asked.Name)
			}
			groups[asked.Group] = true
		}
	}
	identity, dataset, split, err := suiteIdentities(suite, suite.table())
	if err != nil {
		return tablePredictionPlan{}, err
	}
	return tablePredictionPlan{identity: identity, dataset: dataset, split: split, suite: suite}, nil
}

func bindTablePrediction(compiled tablePredictionPlan, authorities ExactAuthorities) (Plan, error) {
	return bindKindPlan(compiled.dataset, compiled.split, compiled.identity, compiled.suite, TablePredictionKind, authorities)
}

// evaluateTablePrediction asks the model for the class of every row, the rows of one request together after the
// context, and publishes the share given their own class, every row counted.
func evaluateTablePrediction(ctx context.Context, repository artifact.Repository, runtime Runtime, compiled tablePredictionPlan, plan Plan) (suiteResult, error) {
	predictor, predicts := runtime.(tablePredictor)
	if ctx == nil || repository == nil || !predicts || compiled.identity != plan.body.CaseProfile {
		return suiteResult{}, errors.New("evaluation: table-prediction authority differs, or the model predicts no table")
	}
	contents, err := datasetContents(compiled.dataset, compiled.split, compiled.suite.table(), tablePredictionDatasetContract, tablePredictionSplitContract)
	if err != nil {
		return suiteResult{}, err
	}
	if err := publishPlanAuthorities(ctx, repository, plan, contents); err != nil {
		return suiteResult{}, err
	}
	labels, context := make([]int, len(compiled.suite.Context)), make([][]float32, len(compiled.suite.Context))
	for index, row := range compiled.suite.Context {
		labels[index], context[index] = row.Class, row.Columns
	}
	report := tablePredictionReport{Version: artifact.InitialDocumentVersion, Plan: plan.identity, Dataset: compiled.dataset}
	counts, right := map[int]classCount{}, 0
	progress := trackProgress(ctx, compiled.suite.Source, len(compiled.suite.Cases))
	for asked := compiled.suite.Cases; len(asked) > 0; {
		// A request's rows stand together (compileTablePrediction).
		end := slices.IndexFunc(asked, func(next TablePredictionCase) bool { return next.Group != asked[0].Group })
		if end < 0 {
			end = len(asked)
		}
		request := asked[:end]
		asked = asked[end:]
		if err := ctx.Err(); err != nil {
			return suiteResult{}, err
		}
		rows := slices.Clone(context)
		for _, asked := range request {
			rows = append(rows, asked.Columns)
		}
		classes, err := predictor.PredictClasses(rows, labels, compiled.suite.Categorical)
		if err != nil {
			return suiteResult{}, fmt.Errorf("evaluation: table-prediction request %q: %w", request[0].Group, err)
		}
		if len(classes) != len(request) {
			return suiteResult{}, fmt.Errorf("evaluation: table-prediction request %q: the model classed %d rows of the %d asked", request[0].Group, len(classes), len(request))
		}
		for index, asked := range request {
			seen := tablePredictionObservation{Name: asked.Name, Predicted: classes[index], Accepted: classes[index] == asked.Class}
			count := counts[asked.Class]
			count.Class = asked.Class
			count.Asked++
			if seen.Accepted {
				count.Right++
				right++
			}
			counts[asked.Class] = count
			report.Observations = append(report.Observations, seen)
			progress.advance()
		}
	}
	for _, count := range counts {
		report.Classes = append(report.Classes, count)
	}
	slices.SortFunc(report.Classes, func(left, next classCount) int { return left.Class - next.Class })
	report.Accuracy = float64(right) / float64(len(report.Observations))
	if report.ID, err = artifact.JSONID(artifact.KindEvaluation, report); err != nil {
		return suiteResult{}, err
	}
	if err := publishCampaignDocument(ctx, repository, report.Plan, report.Dataset, report.ID, tablePredictionReportContract, report); err != nil {
		return suiteResult{}, err
	}
	return suiteResult{Report: report.ID, Metrics: accuracyMetrics(report.Accuracy, nil)}, nil
}

// BuildCreditGPrediction is the table-prediction suite of the held-out credit-g requests (BuildCreditGRequests): every
// query row a case of its request, after the context they all show. Requests that show other context are refused, since
// one suite has one.
func BuildCreditGPrediction(columns []TableColumn) (TablePredictionSuite, error) {
	requests, err := BuildCreditGRequests(columns)
	if err != nil {
		return TablePredictionSuite{}, err
	}
	suite := TablePredictionSuite{Kind: TablePredictionKind, Schema: "overgo/credit-g-prediction/v1", Source: creditGSource}
	for number, document := range requests {
		var request struct {
			X           []float32 `json:"x"`
			Y           []float32 `json:"y"`
			Rows        int       `json:"rows"`
			Cols        int       `json:"cols"`
			TrainRows   int       `json:"train_rows"`
			Categorical []int     `json:"categorical_columns"`
		}
		if err := json.Unmarshal(document, &request); err != nil {
			return TablePredictionSuite{}, err
		}
		rows := make([]TableRow, request.Rows)
		for index := range rows {
			rows[index] = TableRow{Columns: request.X[index*request.Cols : (index+1)*request.Cols], Class: int(request.Y[index])}
		}
		shown, asked := rows[:request.TrainRows], rows[request.TrainRows:]
		if number == 0 {
			suite.Context, suite.Categorical = shown, request.Categorical
		}
		if !slices.Equal(suite.Categorical, request.Categorical) || !slices.EqualFunc(suite.Context, shown, func(left, right TableRow) bool {
			return left.Class == right.Class && slices.Equal(left.Columns, right.Columns)
		}) {
			return TablePredictionSuite{}, fmt.Errorf("evaluation: credit-g request %d shows other context than the first", number)
		}
		group := fmt.Sprintf("%s/%02d", creditGSource, number)
		for index, row := range asked {
			suite.Cases = append(suite.Cases, TablePredictionCase{Name: fmt.Sprintf("%s/%02d", group, index), Group: group, TableRow: row})
		}
	}
	_, err = compileTablePrediction(suite)
	return suite, err
}
