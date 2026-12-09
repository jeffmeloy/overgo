package main

import (
	"bytes"
	"context"
	"io"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

type verificationContentFaultReader struct {
	artifact.Reader
	id     artifact.ID
	absent bool
}

func (r verificationContentFaultReader) OpenContent(ctx context.Context, id artifact.ID) (artifact.Descriptor, io.Reader, bool, error) {
	if id == r.id {
		if r.absent {
			return artifact.Descriptor{}, nil, false, nil
		}
		descriptor, found, err := r.Reader.Artifact(ctx, id)
		return descriptor, bytes.NewReader(bytes.Repeat([]byte{'?'}, int(descriptor.Size))), found, err
	}
	return r.Reader.OpenContent(ctx, id)
}

func TestMediaReceiptProvenance(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "producer")
	store := testcheck.Must(overgodb.Create(path))(t)
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "text/plain", Schema: "overgo/source/v1"}
	content := testcheck.Must(contract.ContentBytes([]byte("package fixture\n")))(t)
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "test/media-overlay", Contents: []artifact.Content{content}}); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	relocated := filepath.Join(root, "consumer")
	testcheck.NoError(t, os.Rename(path, relocated))
	store = overgodbtest.OpenReadOnly(t, relocated)
	missing := testcheck.Must(contract.Identify([]byte("unresolved overlay")))(t)
	const producerPath = "C:/retired/worktree/fixture_test.go"
	valid := mediaValidationCheck{
		Source:      strings.Repeat("a", 40),
		SourceFiles: map[string]string{"fixture.go": content.Descriptor.ID.DigestHex()},
		Harness:     map[string]artifact.ID{producerPath: content.Descriptor.ID},
	}
	for _, test := range []struct {
		name              string
		change            func(*mediaValidationCheck)
		corrupt, accepted bool
	}{
		{name: "relocated content retains producer path", accepted: true},
		{name: "unrelated source file", change: func(*mediaValidationCheck) {
			testcheck.NoError(t, os.WriteFile(filepath.Join(root, "unrelated.txt"), []byte("unrelated change"), 0600))
		}, accepted: true},
		{name: "corrupt content", corrupt: true},
		{name: "missing overlay", change: func(v *mediaValidationCheck) { v.Harness[producerPath] = missing }},
		{name: "invalid overlay identity", change: func(v *mediaValidationCheck) { v.Harness[producerPath] = artifact.ID{} }},
		{name: "empty overlay path", change: func(v *mediaValidationCheck) { v.Harness[""] = content.Descriptor.ID }},
		{name: "invalid producer", change: func(v *mediaValidationCheck) { v.Source = "unknown" }},
		{name: "invalid source hash", change: func(v *mediaValidationCheck) { v.SourceFiles["fixture.go"] = "unknown" }},
		{name: "escaping source path", change: func(v *mediaValidationCheck) { v.SourceFiles["../fixture.go"] = content.Descriptor.ID.DigestHex() }},
	} {
		t.Run(test.name, func(t *testing.T) {
			check := valid
			check.Harness, check.SourceFiles = maps.Clone(valid.Harness), maps.Clone(valid.SourceFiles)
			if test.change != nil {
				test.change(&check)
			}
			var reader artifact.Reader = store
			if test.corrupt {
				reader = verificationContentFaultReader{Reader: store, id: content.Descriptor.ID}
			}
			if err := checkMediaReceiptProvenance(t.Context(), reader, check); (err == nil) != test.accepted {
				t.Fatalf("accepted=%t want=%t: %v", err == nil, test.accepted, err)
			}
		})
	}
}

func TestMediaReceiptAssertions(t *testing.T) {
	const pkg = "overgo/fixture"
	const assertion = "TestGeneration"
	valid := "{\"Action\":\"start\",\"Package\":\"overgo/fixture\"}\n" +
		"{\"Action\":\"run\",\"Package\":\"overgo/fixture\",\"Test\":\"TestGeneration\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/fixture\",\"Test\":\"TestGeneration\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"overgo/fixture\"}\n"
	for _, test := range []struct {
		name, output string
		required     map[string][]string
		passed       bool
	}{
		{"complete", valid, map[string][]string{pkg: {assertion}}, true},
		{"empty denominator", valid, nil, false},
		{"empty package denominator", valid, map[string][]string{pkg: {}}, false},
		{"unrelated pass", valid, map[string][]string{pkg: {"TestOther"}}, false},
		{"same name wrong package", strings.ReplaceAll(valid, pkg, pkg+"other"), map[string][]string{pkg: {assertion}}, false},
		{"omitted assertion", valid, map[string][]string{pkg: {assertion, "TestOther"}}, false},
		{"renamed assertion", strings.ReplaceAll(valid, assertion, assertion+"Renamed"), map[string][]string{pkg: {assertion}}, false},
		{"skipped assertion", strings.ReplaceAll(valid, `"pass"`, `"skip"`), map[string][]string{pkg: {assertion}}, false},
		{"failed assertion", strings.ReplaceAll(valid, `"pass"`, `"fail"`), map[string][]string{pkg: {assertion}}, false},
		{"malformed stream", valid + "{bad json}\n", map[string][]string{pkg: {assertion}}, false},
		{"unfinished package", valid[:strings.LastIndex(strings.TrimSuffix(valid, "\n"), "\n")+1], map[string][]string{pkg: {assertion}}, false},
		{"terminal without acquisition", strings.Join(strings.Split(valid, "\n")[2:], "\n"), map[string][]string{pkg: {assertion}}, false},
		{"repeated lifecycle", valid + valid, map[string][]string{pkg: {assertion}}, false},
		{"duplicate assertion", valid, map[string][]string{pkg: {assertion, assertion}}, false},
		{"two packages same name", valid + strings.ReplaceAll(valid, pkg, pkg+"other"), map[string][]string{pkg: {assertion}, pkg + "other": {assertion}}, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := checkMediaTestReceipt(test.name, []byte(test.output), test.required); (err == nil) != test.passed {
				t.Fatalf("accepted=%v want=%v: %v", err == nil, test.passed, err)
			}
			if got, _ := mediaValidationVerdict([]byte(test.output), test.required); got != test.passed {
				t.Fatal("report and retained acceptance disagree")
			}
		})
	}
}
