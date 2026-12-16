package composition

// SliceView names one of the four views a family of a frozen slice is assigned to: the fit, development and
// comparison views a search reads, and the sealed audit view. It is the one home of a slice's views for the slice
// that assigns them (evaluation's control slice) and every capture taken on one.
type SliceView string

const (
	viewFit         SliceView = "fit"
	viewDevelopment SliceView = "development"
	viewComparison  SliceView = "comparison"
	viewAudit       SliceView = "audit"
)

// sliceViews are the views in the order dataset.FamilyView assigns them; each takes the same share of the digests,
// so no proportion is chosen.
var sliceViews = [...]SliceView{viewFit, viewDevelopment, viewComparison, viewAudit}

// SliceViews are the four views, in the order dataset.FamilyView assigns them.
func SliceViews() []SliceView { return sliceViews[:] }

// Search is the view a search may read that this view is; the sealed audit view, and a name that is no view, is
// none.
func (view SliceView) Search() (SearchView, bool) {
	switch view {
	case viewFit, viewDevelopment, viewComparison:
		return SearchView{view}, true
	}
	return SearchView{}, false
}

// SearchView is a view a search may read. Only the fit, development and comparison views are values of it: the audit
// view cannot be named outside this package, so no caller can ask a slice for the audit families' cases, nor take a
// capture on them.
type SearchView struct{ view SliceView }

var (
	// FitView is the view of the families a search fits its candidates on.
	FitView = SearchView{viewFit}
	// DevelopmentView is the view of the families a search chooses among its fitted candidates on.
	DevelopmentView = SearchView{viewDevelopment}
	// ComparisonView is the view of the fresh families two searches are compared on, read by neither while it searches.
	ComparisonView = SearchView{viewComparison}
)

// View is the slice view a search view is; the zero SearchView is no view.
func (view SearchView) View() SliceView { return view.view }
