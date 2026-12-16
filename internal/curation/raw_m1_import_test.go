package curation

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// referenceManifestFile is golden m1's export manifest (fixtures/golden/m1/export/manifest.json at CrosswalkPinCommit),
// held to the pin's inventory digest.
const (
	referenceManifestFile = "testdata/combine_sharegpt_m1_manifest.json"
	referenceManifestPath = "fixtures/golden/m1/export/manifest.json"
)

// referenceManifest is what the test reads of the manifest: its counts and its exclusions by source and reason.
type referenceManifest struct {
	Counts struct {
		In, Exported, Excluded int
	}
	Excluded []struct {
		Source, Reason string
		Count          int
	}
}

func loadReferenceManifest(t *testing.T) referenceManifest {
	t.Helper()
	data := testcheck.Must(os.ReadFile(referenceManifestFile))(t)
	if digest := sha256.Sum256(data); hex.EncodeToString(digest[:]) != loadReferencePin(t).Inventory.Files[referenceManifestPath] {
		t.Fatalf("%s digests to %x; the pin names %q", referenceManifestFile, digest, loadReferencePin(t).Inventory.Files[referenceManifestPath])
	}
	var manifest referenceManifest
	testcheck.NoError(t, json.Unmarshal(data, &manifest))
	return manifest
}

// dumpOccurrence is an occurrence row of the dump: the accepted record at a source's position and its conversation.
type dumpOccurrence struct {
	ConvID   string `json:"conv_id"`
	Source   string
	Position int
	System   *string
}

// dumpConversation is a conversation row of the dump with the columns the export's selection reads.
type dumpConversation struct {
	ID              string
	DupOf           *string `json:"dup_of"`
	PrefixOf        *string `json:"prefix_of"`
	PrimarySource   string  `json:"primary_source"`
	PrimaryPosition int     `json:"primary_position"`
}

func dumpRows[T any](t *testing.T, files map[string][]byte, table string) []T {
	t.Helper()
	var rows []T
	for _, line := range dumpLines(files, table) {
		var row T
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		rows = append(rows, row)
	}
	return rows
}

// importedIdentity is the record id of an imported conversation file, the reference's ConversationHash of its text
// turns, and its system prompt.
func importedIdentity(t *testing.T, path string) (string, *string) {
	t.Helper()
	var conversation dataset.Conversation
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(path))(t), &conversation))
	var system *string
	var turns []artifact.RecordTurn
	for index, message := range conversation.Messages {
		if index == 0 && message.Role == dataset.RoleSystem {
			system = &message.Content
			continue
		}
		turns = append(turns, artifact.RecordTurn{Role: message.Role, Kind: dataset.TurnText, Text: message.Content})
	}
	return testcheck.Must(artifact.ConversationHash(turns))(t), system
}

// TestRawM1SourcesReachTheAdmittedRowsWithReasons imports golden m1's ten raw text sources (JSON arrays and JSON Lines
// in the alpaca, sharegpt, openai_messages and legacy_combine conventions) each through the ordinary importer,
// ImportCommonFormat, with no source configuration, and holds it to the reference's dump and export manifest:
//   - no file is refused whole for a bad record: a file imports, or, when every record is left out, is refused saying
//     why for each; each names the convention the dump's source table gives it, the old combine output
//     (conv-legacy.jsonl) among them;
//   - every record the reference quarantines is left out at its position with the dump's reason, every accepted record
//     whose conversation holds a tool or media turn is left out as unsupported-kind, and no other record is left out;
//   - the imported files are, in order, the distinct record ids of the source's remaining occurrences, each with its
//     first occurrence's system prompt;
//   - the manifest's exclusions by source and reason, exactly, are the reasons for the records the importer left out
//     among the conversations m1 counts in (neither a duplicate nor a prefix of another), by the source of their
//     primary occurrence, with overlaps-eval taken first and eval-source (a conversation an eval source holds) last as
//     the export orders them; the remaining conversations are the manifest's exported count, each an imported file of
//     its primary source.
//
// Decided by the reference and read from its dump, not by Go (the export is the contract these are matched to): the
// ranking that names a conversation's primary occurrence, the clean and exact stages' duplicate and prefix demotion,
// and the eval-overlap flag. Reviewed differences, record by record in reviewed below: the importer names no inline
// marker set (hermes.jsonl), picks a convention by each record's anchor rather than the source's configuration, and
// reads no media file. images.parquet is the image-caption Parquet source, which the common-format importer does not
// read: its 4 unsupported-kind conversations are counted apart.
func TestRawM1SourcesReachTheAdmittedRowsWithReasons(t *testing.T) {
	t.Parallel()
	root, files := readReferenceIntake(t)
	manifest := loadReferenceManifest(t)
	sources := referenceTextSources(t, files)
	roots, store := overgodbtest.DataRoot(t)

	messages := dumpRows[struct {
		ConvID string `json:"conv_id"`
		Kind   string
	}](t, files, "message")
	withOtherKinds := map[string]bool{}
	for _, message := range messages {
		withOtherKinds[message.ConvID] = withOtherKinds[message.ConvID] || message.Kind != dataset.TurnText
	}
	quarantine := dumpRows[struct {
		Source, Reason string
		Position       int
	}](t, files, "quarantine")
	occurrences := dumpRows[dumpOccurrence](t, files, "occurrence")

	// reviewed is the reason the importer gives where the reference gives another, by source or by source#position:
	// hermes.jsonl's tool turns come from Hermes markers its configuration names and a "tool" speaker the ShareGPT
	// convention does not; part-a.json's record 6 holds no anchor, so it is in no convention here where the configured
	// ShareGPT convention finds no messages; and the importer reads no media file, so a record naming one is refused
	// for it where the reference reads the file into a media turn.
	reviewed := map[string]string{"hermes.jsonl": "unknown-role", "part-a.json#6": "no-convention",
		"part-b.json#12": "media-file-missing", "part-c.jsonl#14": "media-file-missing"}
	use := map[string]string{}
	excludedAt := map[string]string{} // "source#position": the reference's reason for a record the importer left out
	importedBy := map[string][]string{}
	for _, source := range sources {
		use[source.Path] = source.Use
		path := filepath.Join(root, filepath.FromSlash(referenceCorpus), source.Path)
		name := "m1-" + strings.TrimSuffix(source.Path, filepath.Ext(source.Path))
		registered, read, err := dataset.ImportCommonFormat(t.Context(), store, name, path, roots.Datasets)
		leftEmpty := err != nil && len(read.Excluded) > 0 && strings.Contains(err.Error(), "holds no conversation")
		if err != nil && !leftEmpty {
			t.Errorf("%s: the import is refused: %v", source.Path, err)
			continue
		}

		reference := map[int]string{}
		for _, row := range quarantine {
			if row.Source == source.Path {
				reference[row.Position] = row.Reason
			}
		}
		var kept []dumpOccurrence
		for _, occurrence := range occurrences {
			switch {
			case occurrence.Source != source.Path:
			case withOtherKinds[occurrence.ConvID]:
				reference[occurrence.Position] = dataset.UnsupportedKind
			default:
				kept = append(kept, occurrence)
			}
		}
		want := map[int]string{}
		for position, reason := range reference {
			want[position] = cmp.Or(reviewed[fmt.Sprintf("%s#%d", source.Path, position)], reason)
			if reason == dataset.UnsupportedKind {
				want[position] = cmp.Or(reviewed[source.Path], want[position])
			}
		}
		got := map[int]string{}
		for _, exclusion := range read.Excluded {
			got[exclusion.Position] = exclusion.Reason
			excludedAt[fmt.Sprintf("%s#%d", source.Path, exclusion.Position)] = reference[exclusion.Position]
			if exclusion.Detail == "" && exclusion.Reason != "too-deeply-nested" && exclusion.Reason != "nul-byte" {
				t.Errorf("%s: the record at position %d is left out as %s with no detail", source.Path, exclusion.Position, exclusion.Reason)
			}
		}
		if !maps.Equal(got, want) {
			t.Errorf("%s: left out %v, want the reference's %v", source.Path, got, want)
		}
		if formats := []string{source.Convention}; !slices.Equal(read.Formats, formats) && (len(read.Formats) > 0 || slices.ContainsFunc(read.Excluded, func(exclusion dataset.RecordExclusion) bool {
			return exclusion.Reason == dataset.UnsupportedKind
		})) {
			t.Errorf("%s: read as %v, the dump's source table names %s", source.Path, read.Formats, source.Convention)
		}
		if leftEmpty {
			if len(kept) > 0 {
				t.Errorf("%s: refused as holding no conversation, but %d of its records are text conversations", source.Path, len(kept))
			}
			continue
		}

		slices.SortFunc(kept, func(left, right dumpOccurrence) int { return cmp.Compare(left.Position, right.Position) })
		var wantIDs []string
		systems := map[string]*string{}
		for _, occurrence := range kept {
			if _, held := systems[occurrence.ConvID]; !held {
				wantIDs = append(wantIDs, occurrence.ConvID)
				systems[occurrence.ConvID] = occurrence.System
			}
		}
		// Two sources holding the same conversations are one version, located under each name.
		var directory string
		for _, location := range testcheck.Must(store.Locations(t.Context(), registered.Dataset))(t) {
			if filepath.Dir(location.Value) == filepath.Join(roots.Datasets, name) {
				directory = location.Value
			}
		}
		paths := testcheck.Must(filepath.Glob(filepath.Join(directory, "*.json")))(t)
		var gotIDs []string
		for _, path := range paths {
			id, system := importedIdentity(t, path)
			gotIDs = append(gotIDs, id)
			if wantSystem := systems[id]; (system == nil) != (wantSystem == nil) || system != nil && *system != *wantSystem {
				t.Errorf("%s: conversation %s imports with system %v, its first occurrence holds %v", source.Path, id, nullable(system), nullable(wantSystem))
			}
		}
		if !slices.Equal(gotIDs, wantIDs) || len(gotIDs) == 0 {
			t.Errorf("%s: imported %d conversations %v, want the %d distinct ids of its accepted text records %v", source.Path, len(gotIDs), gotIDs, len(wantIDs), wantIDs)
		}
		importedBy[source.Path] = gotIDs
	}

	overlapsEval, inEvalSource := map[string]bool{}, map[string]bool{}
	for _, flag := range dumpRows[struct {
		ConvID string `json:"conv_id"`
		Flag   string
	}](t, files, "conversation_flag") {
		overlapsEval[flag.ConvID] = overlapsEval[flag.ConvID] || flag.Flag == "overlaps-eval"
	}
	for _, occurrence := range occurrences {
		inEvalSource[occurrence.ConvID] = inEvalSource[occurrence.ConvID] || use[occurrence.Source] == "eval"
	}
	gotExcluded := map[string]int{}
	var in, admitted int
	var unread []string
	for _, conversation := range dumpRows[dumpConversation](t, files, "conversation") {
		if conversation.DupOf != nil || conversation.PrefixOf != nil {
			continue
		}
		if _, read := use[conversation.PrimarySource]; !read {
			unread = append(unread, conversation.PrimarySource+" "+conversation.ID)
			continue
		}
		in++
		reason := excludedAt[fmt.Sprintf("%s#%d", conversation.PrimarySource, conversation.PrimaryPosition)]
		switch {
		case overlapsEval[conversation.ID]:
			reason = "overlaps-eval"
		case reason != "":
		case inEvalSource[conversation.ID]:
			reason = "eval-source"
		default:
			admitted++
			if !slices.Contains(importedBy[conversation.PrimarySource], conversation.ID) {
				t.Errorf("conversation %s is admitted, but no imported file of its primary source %s holds it", conversation.ID, conversation.PrimarySource)
			}
			continue
		}
		gotExcluded[conversation.PrimarySource+" "+reason]++
	}
	wantExcluded := map[string]int{}
	unreadCount := 0
	for _, row := range manifest.Excluded {
		if _, read := use[row.Source]; !read {
			unreadCount += row.Count
			continue
		}
		wantExcluded[row.Source+" "+row.Reason] += row.Count
	}
	if !maps.Equal(gotExcluded, wantExcluded) {
		t.Errorf("exclusions by source and reason %v, want the manifest's %v", gotExcluded, wantExcluded)
	}
	if in+len(unread) != manifest.Counts.In || admitted != manifest.Counts.Exported || len(unread) != unreadCount {
		t.Errorf("%d conversations in and %d admitted, %d of an unread source (%v); the manifest counts %d in, %d exported and %d excluded of the unread sources",
			in, admitted, len(unread), unread, manifest.Counts.In, manifest.Counts.Exported, unreadCount)
	}
	t.Logf("matched: %v; admitted %d of %d; not read by the importer: %v", gotExcluded, admitted, in, unread)
}
