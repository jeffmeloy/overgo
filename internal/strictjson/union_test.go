package strictjson

import "testing"

// TestStringTellsAStringFromAnotherKind holds String to its three answers: a string is read, a value of another kind is
// no string and no error, and a string that does not decode is an error.
func TestStringTellsAStringFromAnotherKind(t *testing.T) {
	t.Parallel()
	if text, isText, err := String([]byte(` "a\nb"`)); err != nil || !isText || text != "a\nb" {
		t.Fatalf("a string reads as %q %t (%v)", text, isText, err)
	}
	for _, other := range []string{`["a"]`, `{"a":1}`, `12`, `true`, `null`, ``} {
		if _, isText, err := String([]byte(other)); err != nil || isText {
			t.Errorf("%q reads as a string %t (%v); want another kind and no error", other, isText, err)
		}
	}
	if _, isText, err := String([]byte(`"\x"`)); err == nil || isText {
		t.Errorf("a string that does not decode reads as a string %t with no error; want an error", isText)
	}
}

// TestKindNamesEachValuesKind holds Kind to the kind each JSON value begins with, past white space.
func TestKindNamesEachValuesKind(t *testing.T) {
	t.Parallel()
	for data, want := range map[string]ValueKind{
		``: KindNone, " \n": KindNone, `"a"`: KindString, `-1`: KindNumber, `0.5`: KindNumber, `true`: KindBool,
		` false`: KindBool, `null`: KindNull, `[1]`: KindArray, "\t{}": KindObject, `x`: KindOther,
	} {
		if got := Kind([]byte(data)); got != want {
			t.Errorf("Kind(%q) = %d, want %d", data, got, want)
		}
	}
}
