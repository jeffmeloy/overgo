package artifact

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

type codecFixture struct {
	Names []string `json:"names"`
	ID    ID       `json:"-"`
}

type absentDocumentReader struct{ Reader }

func (absentDocumentReader) OpenContent(context.Context, ID) (Descriptor, io.Reader, bool, error) {
	return Descriptor{}, nil, false, nil
}

type codecAliasReader struct {
	documentReader
	alias ID
}

func (r codecAliasReader) ResolveAlias(context.Context, string) (ID, bool, error) {
	return r.alias, r.alias.Valid(), nil
}

type missingAliasTargetReader struct{ codecAliasReader }

func (missingAliasTargetReader) OpenContent(context.Context, ID) (Descriptor, io.Reader, bool, error) {
	return Descriptor{}, nil, false, nil
}

type codecLineageReader struct {
	documentReader
	parents []Lineage
	known   map[ID]bool
}

func (reader codecLineageReader) Artifact(_ context.Context, id ID) (Descriptor, bool, error) {
	return Descriptor{ID: id}, reader.known[id], nil
}

func (reader codecLineageReader) Parents(context.Context, ID) ([]Lineage, error) {
	return slices.Clone(reader.parents), nil
}

func TestDocumentCodecReadOwnsCanonicalLifecycle(t *testing.T) {
	const expectedEncodesPerOperation = 1
	contract := DocumentContract{
		Kind: KindEvidence, MediaType: "application/vnd.overgo.codec-fixture+json",
		Schema: "overgo/codec-fixture/v1",
	}
	encodeCalls := 0
	codec := DocumentCodec[codecFixture]{
		Name: "codec fixture", Contract: contract,
		Decode: func(data []byte, value *codecFixture) error { return json.Unmarshal(data, value) },
		Encode: func(value codecFixture) ([]byte, error) {
			encodeCalls++
			return json.Marshal(value)
		},
		Canonicalize: func(value *codecFixture) error {
			slices.Sort(value.Names)
			return nil
		},
		Clone:       DeepCopy[codecFixture](),
		Identity:    func(value codecFixture) ID { return value.ID },
		SetIdentity: func(value *codecFixture, id ID) { value.ID = id },
	}
	input := codecFixture{Names: []string{"second", "first"}}
	document := testcheck.Must(codec.New(input))(t)
	if input.Names[0] != "second" || !slices.Equal(document.Names, []string{"first", "second"}) {
		t.Fatalf("input/document names = %v/%v", input.Names, document.Names)
	}
	encodeCalls = 0
	content := testcheck.Must(codec.Content(document))(t)
	if encodeCalls != expectedEncodesPerOperation {
		t.Fatalf("content encoded %d times", encodeCalls)
	}
	encodeCalls = 0
	parsed, err := codec.Parse(content.Data)
	if err != nil || parsed.ID != document.ID || !slices.Equal(parsed.Names, document.Names) {
		t.Fatalf("parsed document = %+v/%v", parsed, err)
	}
	if encodeCalls != expectedEncodesPerOperation {
		t.Fatalf("parse encoded %d times", encodeCalls)
	}
	loaded, ok, err := codec.Read(t.Context(), documentReader{content: content}, document.ID)
	if err != nil || !ok || loaded.ID != document.ID || !slices.Equal(loaded.Names, document.Names) {
		t.Fatalf("read document = %+v/%v/%v", loaded, ok, err)
	}
	corrupt := Content{Descriptor: content.Descriptor, Data: []byte(`{"names":["first","xxxxxx"]}`)}
	if _, _, err := codec.Read(t.Context(), documentReader{content: corrupt}, document.ID); err == nil {
		t.Fatal("canonical bytes with a different content identity were accepted")
	}
	required, err := codec.Require(t.Context(), documentReader{content: content}, document.ID)
	if err != nil || required.ID != document.ID {
		t.Fatalf("required document = %+v/%v", required, err)
	}
	verified, err := codec.RequireVerified(
		t.Context(), documentReader{content: content}, document.ID,
		func(_ context.Context, _ Reader, value codecFixture) error {
			if value.ID != document.ID {
				return errors.New("unexpected verified document")
			}
			value.Names[0] = "mutated"
			return nil
		},
	)
	if err != nil || verified.ID != document.ID || !slices.Equal(verified.Names, document.Names) {
		t.Fatalf("verified document = %+v/%v", verified, err)
	}
	verified, err = codec.RequireVerified(
		t.Context(), documentReader{content: content}, document.ID,
		func(context.Context, Reader, codecFixture) error { return errors.New("rejected") },
	)
	if err == nil || verified.ID.Valid() || verified.Names != nil {
		t.Fatalf("rejected verified document = %+v/%v", verified, err)
	}
	if _, err := codec.RequireVerified(t.Context(), documentReader{content: content}, document.ID, nil); err == nil {
		t.Fatal("nil document verifier accepted")
	}
	parent := testcheck.Must(IdentifyBytes(KindEvidence, []byte("codec lineage parent")))(t)
	lineage := DependencyLineage(document.ID, parent)
	lineageReader := codecLineageReader{
		documentReader: documentReader{content: content}, parents: lineage, known: map[ID]bool{parent: true},
	}
	lineageValue, err := codec.RequireExactLineage(t.Context(), lineageReader, document.ID, func(codecFixture) []Lineage {
		return lineage
	})
	if err != nil || lineageValue.ID != document.ID {
		t.Fatalf("lineage document = %+v/%v", lineageValue, err)
	}
	lineageReader.known[parent] = false
	if _, err := codec.RequireExactLineage(t.Context(), lineageReader, document.ID, func(codecFixture) []Lineage {
		return lineage
	}); err == nil {
		t.Fatal("dangling lineage parent accepted")
	}
	if _, err := codec.RequireExactLineage(t.Context(), lineageReader, document.ID, nil); err == nil {
		t.Fatal("nil lineage derivation accepted")
	}
	if _, err := codec.Require(t.Context(), absentDocumentReader{}, document.ID); err == nil {
		t.Fatal("absent required document accepted")
	}
	resolved, found, err := codec.Resolve(t.Context(), codecAliasReader{
		documentReader: documentReader{content: content}, alias: document.ID,
	}, "current")
	if err != nil || !found || resolved.ID != document.ID {
		t.Fatalf("resolved document = %+v/%v/%v", resolved, found, err)
	}
	if _, found, err := codec.Resolve(t.Context(), codecAliasReader{}, "missing"); err != nil || found {
		t.Fatalf("absent alias = %v/%v", found, err)
	}
	if _, found, err := codec.Resolve(t.Context(), missingAliasTargetReader{codecAliasReader{alias: document.ID}}, "broken"); err == nil || !found {
		t.Fatalf("missing target = %v/%v", found, err)
	}
	mutated := document
	mutated.Names = []string{"second", "first"}
	if err := codec.ValidateIdentity(mutated); err == nil {
		t.Fatal("non-canonical document accepted")
	}
	if _, err := codec.Parse([]byte(`{"names":["second","first"]}`)); err == nil {
		t.Fatal("non-canonical encoding accepted")
	}
}

// TestAParsedDocumentIsNotCloned holds a typed read to the value it decoded.
//   - Parse, Read and Normalize return the slices their decode made, because nothing else holds them
//   - a Clone that also normalizes still runs once on each parsed document
func TestAParsedDocumentIsNotCloned(t *testing.T) {
	codec := JSONDocumentCodec(
		"codec fixture", KindEvidence, "application/vnd.overgo.codec-fixture+json", "overgo/codec-fixture/v1",
		func(value *codecFixture) error {
			slices.Sort(value.Names)
			return nil
		},
		func(value codecFixture) ID { return value.ID },
		func(value *codecFixture, id ID) { value.ID = id },
	)
	decode := codec.Decode
	var decoded *string
	codec.Decode = func(data []byte, value *codecFixture) error {
		err := decode(data, value)
		if len(value.Names) > 0 {
			decoded = &value.Names[0]
		}
		return err
	}
	document := testcheck.Must(codec.New(codecFixture{Names: []string{"second", "first"}}))(t)
	content := testcheck.Must(codec.Content(document))(t)
	parsed := testcheck.Must(codec.Parse(content.Data))(t)
	if parsed.ID != document.ID || &parsed.Names[0] != decoded {
		t.Fatalf("Parse returned a copy of the document it decoded: %+v", parsed)
	}
	loaded, ok, err := codec.Read(t.Context(), documentReader{content: content}, document.ID)
	if err != nil || !ok || loaded.ID != document.ID || &loaded.Names[0] != decoded {
		t.Fatalf("Read returned a copy of the document it decoded: %+v/%v/%v", loaded, ok, err)
	}
	normalized, _, err := codec.Normalize(content.Data)
	if err != nil || normalized.ID != document.ID || &normalized.Names[0] != decoded {
		t.Fatalf("Normalize returned a copy of the document it decoded: %+v/%v", normalized, err)
	}

	clones := 0
	normalizing := codec.WithClone(func(value codecFixture) codecFixture {
		clones++
		value.Names = slices.Clone(value.Names)
		return value
	})
	if parsed := testcheck.Must(normalizing.Parse(content.Data))(t); clones != 1 || parsed.ID != document.ID {
		t.Fatalf("a normalizing clone ran %d times on a parsed document: %+v", clones, parsed)
	}
}
