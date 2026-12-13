package strictjson

import (
	"bytes"
	"encoding/json"
)

// ValueKind is the kind of a JSON value, by the first byte past its white space (Kind).
type ValueKind int

const (
	// KindNone is no value: empty data, or white space alone.
	KindNone ValueKind = iota
	// KindString is a string.
	KindString
	// KindNumber is a number.
	KindNumber
	// KindBool is true or false.
	KindBool
	// KindNull is null.
	KindNull
	// KindArray is an array.
	KindArray
	// KindObject is an object.
	KindObject
	// KindOther is a byte no JSON value begins with, which a decode refuses.
	KindOther
)

// Kind names the kind of the JSON value data holds by its first byte past white space, so a field that takes values
// of more than one kind (a message's content as a string or parts, a logit bias as a number or false) is read as the
// kind it holds, and no decode's failure is taken for another kind.
func Kind(data []byte) ValueKind {
	trimmed := bytes.TrimLeft(data, " \t\r\n")
	if len(trimmed) == 0 {
		return KindNone
	}
	switch first := trimmed[0]; {
	case first == '"':
		return KindString
	case first == '-' || first >= '0' && first <= '9':
		return KindNumber
	case first == 't' || first == 'f':
		return KindBool
	case first == 'n':
		return KindNull
	case first == '[':
		return KindArray
	case first == '{':
		return KindObject
	}
	return KindOther
}

// String reads data as a JSON value that may be a string (Kind): the string and true where it holds one, false where it
// holds a value of another kind, which its caller reads as that kind, and the error where it holds a string that does
// not decode.
func String(data []byte) (string, bool, error) {
	if Kind(data) != KindString {
		return "", false, nil
	}
	var text string
	if err := json.Unmarshal(data, &text); err != nil {
		return "", false, err
	}
	return text, true, nil
}
