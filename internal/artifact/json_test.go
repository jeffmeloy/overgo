package artifact

import (
	"context"
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// contractedNames is a contracted document whose own check requires a name.
type contractedNames struct {
	Names []string `json:"names"`
}

func (names contractedNames) Validate() error {
	if len(names.Names) == 0 {
		return errors.New("contracted names: no name")
	}
	return nil
}

var errStoreFailed = errors.New("store failed")

type failingDocumentReader struct{ Reader }

func (failingDocumentReader) OpenContent(context.Context, ID) (Descriptor, io.Reader, bool, error) {
	return Descriptor{}, nil, false, errStoreFailed
}

// TestAContractedDocumentIsReadOnce holds the one read of a contracted JSON document to every refusal its readers
// kept by hand: an absent or unreadable document, one stored under another schema, kind or identity, and bytes that
// strict JSON refuses are refused by RequireJSON and RequireCanonicalJSON alike, naming the contract and the id; a
// value that fails its own check or whose canonical JSON is not the stored document is refused by RequireCanonicalJSON
// alone. A refusal returns the zero value.
func TestAContractedDocumentIsReadOnce(t *testing.T) {
	contract := DocumentContract{Kind: KindOutput, MediaType: JSONMediaType, Schema: "test/contracted-names/v1"}
	stored := func(contract DocumentContract, data string) Content {
		return testcheck.Must(contract.ContentBytes([]byte(data)))(t)
	}
	canonical := stored(contract, `{"names":["a"]}`)
	empty := stored(contract, `{"names":[]}`)
	spaced := stored(contract, `{"names": ["a"]}`)
	foreignSchema := stored(DocumentContract{Kind: KindOutput, MediaType: JSONMediaType, Schema: "test/other-names/v1"}, `{"names":["a"]}`)
	foreignKind := stored(DocumentContract{Kind: KindEvidence, MediaType: JSONMediaType, Schema: contract.Schema}, `{"names":["a"]}`)
	unknown := stored(contract, `{"names":["a"],"extra":1}`)
	duplicate := stored(contract, `{"names":["a"],"names":["b"]}`)
	named := contractedNames{Names: []string{"a"}}
	for _, test := range []struct {
		name      string
		reader    Reader
		id        ID
		want      contractedNames
		plain     string // RequireJSON's refusal, "" when it reads want
		canonical string // RequireCanonicalJSON's refusal, "" when it reads want
	}{
		{"canonical", documentReader{content: canonical}, canonical.Descriptor.ID, named, "", ""},
		{"absent", absentDocumentReader{}, canonical.Descriptor.ID, named, "is absent", "is absent"},
		{"unreadable", failingDocumentReader{}, canonical.Descriptor.ID, named, errStoreFailed.Error(), errStoreFailed.Error()},
		{"another schema", documentReader{content: foreignSchema}, foreignSchema.Descriptor.ID, named, "incompatible document content", "incompatible document content"},
		{"another kind", documentReader{content: foreignKind}, foreignKind.Descriptor.ID, named, "incompatible document content", "incompatible document content"},
		{"another id", documentReader{content: canonical}, spaced.Descriptor.ID, named, "incompatible document content", "incompatible document content"},
		{"unknown field", documentReader{content: unknown}, unknown.Descriptor.ID, named, "decode", "decode"},
		{"duplicate name", documentReader{content: duplicate}, duplicate.Descriptor.ID, named, "decode", "decode"},
		{"invalid value", documentReader{content: empty}, empty.Descriptor.ID, contractedNames{Names: []string{}}, "", "contracted names: no name"},
		{"not canonical", documentReader{content: spaced}, spaced.Descriptor.ID, named, "", "is not canonical"},
	} {
		t.Run(test.name, func(t *testing.T) {
			judge := func(reader string, value contractedNames, err error, refusal string) {
				switch {
				case refusal == "" && (err != nil || !reflect.DeepEqual(value, test.want)):
					t.Errorf("%s read %+v, %v, want %+v", reader, value, err, test.want)
				case refusal == "":
				case err == nil || !strings.Contains(err.Error(), refusal) || !reflect.DeepEqual(value, contractedNames{}):
					t.Errorf("%s read %+v, %v, want the zero value refused with %q", reader, value, err, refusal)
				case !strings.Contains(err.Error(), contract.Schema) || !strings.Contains(err.Error(), test.id.String()):
					t.Errorf("%s refusal %q names no contract %s and id %s", reader, err, contract.Schema, test.id)
				case refusal == errStoreFailed.Error() && !errors.Is(err, errStoreFailed):
					t.Errorf("%s refusal %q does not wrap the store's error", reader, err)
				}
			}
			value, err := RequireJSON[contractedNames](t.Context(), test.reader, contract, test.id)
			judge("RequireJSON", value, err, test.plain)
			value, err = RequireCanonicalJSON[contractedNames](t.Context(), test.reader, contract, test.id)
			judge("RequireCanonicalJSON", value, err, test.canonical)
		})
	}
}
