package evaluation

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// creditGFixture is a table of the credit-g shape: an identifying text
// column whose sorted index is the row itself, a text column of three values,
// an integer column, and the class of each row, three rows in ten bad, with
// rows enough of each class for every request.
func creditGFixture() []TableColumn {
	identity := TableColumn{Name: "identity"}
	purpose := TableColumn{Name: "purpose"}
	amount := TableColumn{Name: "amount", Integer: true}
	class := TableColumn{Name: creditGLabel}
	for row := range 1000 {
		identity.Cells = append(identity.Cells, fmt.Sprintf("row-%04d", row))
		purpose.Cells = append(purpose.Cells, []string{"car", "education", "repairs"}[row%3])
		amount.Cells = append(amount.Cells, fmt.Sprint(250+(row*7919)%9001))
		label := creditGGood
		if row%10 < 3 {
			label = creditGBad
		}
		class.Cells = append(class.Cells, label)
	}
	return []TableColumn{identity, purpose, amount, class}
}

// creditGRequest is a built request as the tabular objective reads it.
type creditGRequest struct {
	Task        string    `json:"task"`
	X           []float64 `json:"x"`
	Y           []float64 `json:"y"`
	Rows        int       `json:"rows"`
	Cols        int       `json:"cols"`
	TrainRows   int       `json:"train_rows"`
	Categorical []int     `json:"categorical_columns"`
}

// creditGRequestsOf builds a table's requests and reads each.
func creditGRequestsOf(t *testing.T, table []TableColumn) []creditGRequest {
	t.Helper()
	var requests []creditGRequest
	for _, document := range testcheck.Must(BuildCreditGRequests(table))(t) {
		var request creditGRequest
		testcheck.NoError(t, json.Unmarshal(document, &request))
		requests = append(requests, request)
	}
	return requests
}

// TestCreditGRequestsAreDisjointAndStandardized holds the requests to their
// construction: sixteen requests, each asking about thirty rows, nine bad and
// twenty-one good customers; no row asked about twice; the context of every
// request the same rows, all those no request asks about, at the table's own
// share of each class, so that no query row's class is shown anywhere; a text
// column its value's index in the sorted values the context rows hold, and
// the unknown code in a query row whose value none of them holds, as every
// query row's identity is; an integer column standardized by the context
// rows; the same table building the same bytes; and a table without the
// classes, with a third class, with too few rows of one, or with no row left
// for the context refused.
func TestCreditGRequestsAreDisjointAndStandardized(t *testing.T) {
	t.Parallel()
	table := creditGFixture()
	built := testcheck.Must(BuildCreditGRequests(table))(t)
	if again, _ := BuildCreditGRequests(table); len(built) != creditGRequests || !slices.EqualFunc(built, again, slices.Equal[[]byte]) {
		t.Fatalf("the same table built %d requests, and not the same bytes twice", len(built))
	}
	context, queries, err := creditGSplit(table[3].Cells)
	testcheck.NoError(t, err)
	query := creditGBadRows + creditGGoodRows
	if len(context) != len(table[0].Cells)-creditGRequests*query || len(queries) != creditGRequests {
		t.Fatalf("the split shows %d context rows to %d requests", len(context), len(queries))
	}
	// A context row's identity is its place among the context rows' identities, which sort as their rows do.
	place := map[int]float64{}
	for index, row := range slices.Sorted(slices.Values(context)) {
		place[row] = float64(index)
	}
	asked := map[int]int{}
	for index, request := range creditGRequestsOf(t, table) {
		order := slices.Concat(context, queries[index])
		if request.Task != "classification" || request.Rows != len(order) || request.Cols != 3 || request.TrainRows != len(context) ||
			len(request.X) != len(order)*request.Cols || len(request.Y) != len(order) || !slices.Equal(request.Categorical, []int{0, 1}) {
			t.Fatalf("request %d = %s rows %d cols %d train %d categorical %v", index, request.Task, request.Rows, request.Cols, request.TrainRows, request.Categorical)
		}
		var sum, squares, contextGood, queryGood float64
		for position, source := range order {
			identity, purpose, amount := request.X[position*3], request.X[position*3+1], request.X[position*3+2]
			known, shown := place[source]
			if !shown {
				known = -1 // TabFM reserves -1 for categories absent from the context.
			}
			if identity != known || purpose != float64(source%3) || request.Y[position] != creditGClassOf(table, source) {
				t.Fatalf("request %d row %d: identity %v purpose %v class %v do not belong to source row %d, whose identity is %v", index, position, identity, purpose, request.Y[position], source, known)
			}
			if position >= len(context) {
				if asked[source]++; asked[source] > 1 || shown {
					t.Fatalf("row %d is asked about twice, or shown as context and asked about", source)
				}
				queryGood += request.Y[position]
				continue
			}
			sum, squares, contextGood = sum+amount, squares+amount*amount, contextGood+request.Y[position]
		}
		// The table's seven good rows in ten, in the query and in the context.
		if queryGood != creditGGoodRows || contextGood*float64(query) != creditGGoodRows*float64(len(context)) {
			t.Fatalf("request %d shows %v good context rows and asks about %v good, want the table's share of each class", index, contextGood, queryGood)
		}
		// Standardized by the context rows: their mean is zero and their spread one, to the last decimal a value
		// keeps. Each value is rounded by at most half of it, and the mean and the spread move by no more.
		kept := math.Pow10(-creditGDecimals)
		mean := sum / float64(len(context))
		if spread := math.Sqrt(squares/float64(len(context)) - mean*mean); math.Abs(mean) > kept || math.Abs(spread-1) > kept {
			t.Fatalf("request %d context amounts have mean %v and spread %v, want 0 and 1", index, mean, spread)
		}
	}
	if len(asked) != creditGRequests*query {
		t.Fatalf("the requests ask about %d distinct rows", len(asked))
	}
	for name, change := range map[string]func([]TableColumn) []TableColumn{
		"no class column": func(columns []TableColumn) []TableColumn { return columns[:3] },
		"a third class": func(columns []TableColumn) []TableColumn {
			columns[3].Cells = slices.Clone(columns[3].Cells)
			columns[3].Cells[5] = "unknown"
			return columns
		},
		"too few rows": func(columns []TableColumn) []TableColumn {
			for index := range columns {
				columns[index].Cells = columns[index].Cells[:400]
			}
			return columns
		},
		"no row left for the context": func(columns []TableColumn) []TableColumn {
			for index := range columns {
				columns[index].Cells = columns[index].Cells[:creditGRequests*(creditGBadRows+creditGGoodRows)]
			}
			return columns
		},
		"an integer that is not one": func(columns []TableColumn) []TableColumn {
			columns[2].Cells = slices.Clone(columns[2].Cells)
			columns[2].Cells[0] = "many"
			return columns
		},
	} {
		if _, err := BuildCreditGRequests(change(creditGFixture())); err == nil {
			t.Errorf("a table with %s built requests", name)
		}
	}
}

// TestCreditGQueryCategoriesCannotChangeContext holds a request's context to the context rows alone. A value only one
// query row holds, sorting before every other, is given the unknown code where that row is asked about and changes
// nothing else: no cell of any request's context, all sixteen of which it renumbered when a value was numbered among
// every row's, and no other query row. The same value held by a context row is numbered, first, and every other value
// moves up one in the context and the query rows alike.
func TestCreditGQueryCategoriesCannotChangeContext(t *testing.T) {
	t.Parallel()
	table := creditGFixture()
	context, queries, err := creditGSplit(table[3].Cells)
	testcheck.NoError(t, err)
	before := creditGRequestsOf(t, table)
	const first = "appliance"
	asked, held := queries[len(queries)/2][0], context[len(context)/2]
	queried, shown := creditGFixture(), creditGFixture()
	queried[1].Cells[asked], shown[1].Cells[held] = first, first
	unknown, numbered := creditGRequestsOf(t, queried), creditGRequestsOf(t, shown)
	for request, was := range before {
		for position, source := range slices.Concat(context, queries[request]) {
			at := position*was.Cols + 1
			alone, moved := float64(source%3), float64(source%3+1)
			if source == asked {
				alone = -1 // A category absent from the fit has no ordinal.
			}
			if source == held {
				moved = 0
			}
			if unknown[request].X[at] != alone || numbered[request].X[at] != moved {
				t.Fatalf("request %d row %d, source row %d, reads purpose %v with the value held by a query row alone and %v with it held by a context row, want %v and %v",
					request, position, source, unknown[request].X[at], numbered[request].X[at], alone, moved)
			}
		}
		for at := range was.X {
			if at%was.Cols != 1 && (unknown[request].X[at] != was.X[at] || numbered[request].X[at] != was.X[at]) {
				t.Fatalf("request %d cell %d of another column changed with one row's purpose", request, at)
			}
		}
	}
}

// creditGClassOf is the class number the fixture gives a source row.
func creditGClassOf(table []TableColumn, row int) float64 {
	if table[3].Cells[row] == creditGGood {
		return 1
	}
	return 0
}

// TestSeededPythonRandomDrawsWhatCPythonDraws holds the seeded generator to
// CPython 3.13's random.Random(17): its first three 32-bit outputs and its
// shuffle of the ten integers from zero, recorded from that interpreter.
func TestSeededPythonRandomDrawsWhatCPythonDraws(t *testing.T) {
	t.Parallel()
	random := seededPythonRandom(creditGSeed)
	if got := []uint32{random.next(), random.next(), random.next()}; !slices.Equal(got, []uint32{2241903809, 1778837931, 3464710496}) {
		t.Fatalf("first outputs = %v", got)
	}
	values := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	seededPythonRandom(creditGSeed).shuffle(values)
	if !slices.Equal(values, []int{7, 3, 0, 5, 1, 9, 2, 4, 6, 8}) {
		t.Fatalf("shuffle = %v", values)
	}
}
