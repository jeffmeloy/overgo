package webuilane

import "testing"

// TestTheLibraryAndDataTabsBuildNoControlByHand holds the Library, Datasets and Evaluations tabs to the one builder of
// a form (page-forms/data-tabs): none of their scripts builds an input, a select or a text area itself. Sixteen had
// been typed there, the Library's named to a person by a placeholder alone, which is gone once the person types; each
// is now a control the builder draws, and the Library's stand under labels.
func TestTheLibraryAndDataTabsBuildNoControlByHand(t *testing.T) {
	t.Parallel()
	sources := clientJavaScript(t)
	for _, name := range []string{"mod/discovery.js", "mod/datasets.js", "mod/evaluations.js"} {
		source, held := sources[name]
		if !held {
			t.Fatalf("the client holds no %s", name)
		}
		if counted, _, _ := scriptCensus(name, source); counted.HandBuiltControls != 0 {
			t.Errorf("%s builds %d controls by hand; want each drawn by the builder", name, counted.HandBuiltControls)
		}
	}
}
