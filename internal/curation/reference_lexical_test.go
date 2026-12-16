package curation

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"maps"
	"math/big"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/testcheck"
)

// referenceNearCandidates is golden m2's near_candidate table (fixtures/golden/m2/dump/near_candidate.jsonl at
// CrosswalkPinCommit), its bytes unchanged under gzip, held to the pin's inventory digest: the lexical column of its
// rows is the published result of the reference's BM25.
const (
	referenceNearCandidateFile = "testdata/combine_sharegpt_m2_near_candidate.jsonl.gz"
	referenceM2Dump            = "fixtures/golden/m2/dump/"
)

// readReferenceNearCandidates reads the near_candidate rows that hold a lexical ratio, as their a, b and lexical
// columns, sorted.
func readReferenceNearCandidates(t *testing.T) []string {
	t.Helper()
	return projected(t, readPinnedNearCandidateRows(t), func(row map[string]any) bool {
		delete(row, "embedding")
		return row["lexical"] != nil
	})
}

// referenceSpecFile is the reference's specification (docs/SPEC.md at CrosswalkPinCommit), its bytes unchanged under
// gzip, held to the pin's spec digest: §16 states BM25's constants and §17 the lexical source's settings.
const referenceSpecFile = "testdata/combine_sharegpt_spec.md.gz"

// readReferenceSpec is the pinned specification's text, held to the pin's spec digest.
func readReferenceSpec(t *testing.T) string {
	t.Helper()
	pin := loadReferencePin(t)
	data := testcheck.Must(io.ReadAll(testcheck.Must(gzip.NewReader(bytes.NewReader(testcheck.Must(os.ReadFile(referenceSpecFile))(t))))(t)))(t)
	if digest := sha256.Sum256(data); hex.EncodeToString(digest[:]) != pin.Spec.SHA256 {
		t.Fatalf("%s unpacks to bytes digesting to %x; the pin names %q for %s", referenceSpecFile, digest, pin.Spec.SHA256, pin.Spec.Path)
	}
	return string(data)
}

// readLexicalSettings reads BM25's k1 and b from SPEC §16 and the lexical source's query_terms, neighbours and
// lexical_floor from §17, each as the section writes it.
func readLexicalSettings(t *testing.T) lexicalSettings {
	t.Helper()
	data := readReferenceSpec(t)
	section := func(number string) string {
		_, after, found := strings.Cut(data, "\n## "+number+". ")
		if !found {
			t.Fatalf("the specification has no section %s", number)
		}
		text, _, _ := strings.Cut(after, "\n## ")
		return strings.Join(strings.Fields(text), " ")
	}
	value := func(text, pattern string) string {
		match := regexp.MustCompile(pattern).FindStringSubmatch(text)
		if match == nil {
			t.Fatalf("the specification does not state %s", pattern)
		}
		return match[1]
	}
	statistics, duplicates := section("16"), section("17")
	return lexicalSettings{
		k1:         testcheck.Must(strconv.ParseFloat(value(statistics, `k1 = ([0-9.]+),`), 64))(t),
		b:          testcheck.Must(strconv.ParseFloat(value(statistics, `\bb = ([0-9.]+),`), 64))(t),
		floor:      testcheck.Must(strconv.ParseFloat(value(duplicates, "`lexical_floor` \\(([0-9.]+)\\)"), 64))(t),
		queryTerms: testcheck.Must(strconv.Atoi(value(duplicates, "`query_terms` \\(([0-9]+)\\)")))(t),
		neighbours: testcheck.Must(strconv.Atoi(value(duplicates, "`neighbours` \\(([0-9]+)\\)")))(t),
	}
}

// requirePinnedTable fails unless the rows, written as the dump writes a table (each row and a line feed), digest to
// the pin's inventory digest of golden m2's table.
func requirePinnedTable(t *testing.T, table string, rows []string) {
	t.Helper()
	var text strings.Builder
	for _, row := range rows {
		text.WriteString(row + "\n")
	}
	if digest, want := sha256.Sum256([]byte(text.String())), loadReferencePin(t).Inventory.Files[referenceM2Dump+table+".jsonl"]; hex.EncodeToString(digest[:]) != want {
		t.Errorf("%s: %d rows digesting to %x; the pin names %q for golden m2's", table, len(rows), digest, want)
	}
}

// parquetLexicalUnits are term-df's units for the kept conversations whose primary source is images.parquet, which
// Overgo does not read as records (referenceTextSources): their stored turns are the dump's message rows, cleaned with
// the registry, and their clean hash is their conversation row's.
func parquetLexicalUnits(t *testing.T, files map[string][]byte, registry cleanRegistry) []lexicalUnit {
	t.Helper()
	turns := map[string]map[int]dataset.ReferenceTurn{}
	for _, line := range dumpLines(files, "message") {
		var message struct {
			ConvID            string `json:"conv_id"`
			Role, Kind, Value string
			TurnIdx           int `json:"turn_idx"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &message))
		if turns[message.ConvID] == nil {
			turns[message.ConvID] = map[int]dataset.ReferenceTurn{}
		}
		turns[message.ConvID][message.TurnIdx] = dataset.ReferenceTurn{Role: message.Role, Kind: message.Kind, Text: message.Value}
	}
	var units []lexicalUnit
	for _, line := range dumpLines(files, "conversation") {
		var row struct {
			ID            string
			PrimarySource string  `json:"primary_source"`
			CleanHash     string  `json:"clean_hash"`
			DupOf         *string `json:"dup_of"`
			PrefixOf      *string `json:"prefix_of"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(line), &row))
		if row.PrimarySource != "images.parquet" || row.DupOf != nil || row.PrefixOf != nil {
			continue
		}
		stored := make([]dataset.ReferenceTurn, len(turns[row.ID]))
		for index, turn := range turns[row.ID] {
			stored[index] = turn
		}
		cleaned, _, _ := registry.cleanTurns(stored)
		units = append(units, conversationLexicalUnit(referenceConversation{id: row.ID, cleanHash: row.CleanHash, cleaned: cleaned}))
	}
	if len(units) == 0 {
		t.Fatal("golden m2 keeps no images.parquet conversation")
	}
	return units
}

// lexicalState is an index read for comparison: its tables, its lexical pairs over every document and its BM25 scores
// for every document's own query, by document.
type lexicalState struct {
	tables map[string][]string
	pairs  map[[2]string]float64
}

func readLexicalState(index *lexicalIndex, settings lexicalSettings) lexicalState {
	return lexicalState{index.rows(), index.lexicalPairs(slices.Sorted(maps.Keys(index.documents)), settings)}
}

// requireSameLexicalState fails unless two states hold the same rows and the same pair ratios bit for bit.
func requireSameLexicalState(t *testing.T, label string, got, want lexicalState) {
	t.Helper()
	for _, table := range slices.Sorted(maps.Keys(want.tables)) {
		sameRows(t, label+": "+table, got.tables[table], want.tables[table])
	}
	if !maps.Equal(got.pairs, want.pairs) {
		t.Errorf("%s: %d lexical pairs differ from the rebuild's %d in membership or ratio bits; rows %v", label, len(got.pairs), len(want.pairs),
			slices.DeleteFunc(lexicalCandidateRows(got.pairs), func(row string) bool { return slices.Contains(lexicalCandidateRows(want.pairs), row) }))
	}
}

// unitChanges are the units a pass from before to after must retract and apply: before's whose (id, clean hash) after
// lacks, and after's whose before lacks.
func unitChanges(before, after []lexicalUnit) lexicalPass {
	key := func(unit lexicalUnit) [2]string { return [2]string{unit.id, unit.cleanHash} }
	held := func(units []lexicalUnit) map[[2]string]bool {
		keys := map[[2]string]bool{}
		for _, unit := range units {
			keys[key(unit)] = true
		}
		return keys
	}
	inBefore, inAfter := held(before), held(after)
	var changes lexicalPass
	for _, unit := range before {
		if !inAfter[key(unit)] {
			changes.retracted = append(changes.retracted, unit.id)
		}
	}
	for _, unit := range after {
		if !inBefore[key(unit)] {
			changes.applied = append(changes.applied, unit.id)
		}
	}
	slices.Sort(changes.retracted)
	slices.Sort(changes.applied)
	return changes
}

// TestIncrementalLexicalScoresMatchTheM2Rebuild builds the reference's lexical stage over golden m2's kept
// conversations, cleaned and deduplicated by the exact port as TestExactOverlapKeepsHigherPriorityEvalCopiesOutOfTraining
// does them, and holds its lexical_doc, posting and term_df tables to the pin's digests of golden m2's and the lexical
// pairs its BM25 gives to the dump's near_candidate lexical column row for row: 266 documents and 1,929 pairs, the
// ratios written to six decimals, ties by id.
//
// Then, from that index, each change is a pass of term-df over the units the exact stages give the changed
// conversations: an edited conversation (same id, another clean hash), a deleted one, one demoted to a duplicate by a
// higher-priority copy, one demoted to a prefix by a longer conversation, and conv-legacy.jsonl's priority lowered so
// two duplicate groups keep their other member. Each pass retracts and applies exactly the units whose (id, clean hash)
// came or went, writes postings of no other document, and leaves an index whose tables and whose pairs' ratios, bit
// for bit, are those of an index built from nothing on the same units, though no unchanged document was written. Where the
// corpus statistics every score reads moved (an edit, a deletion, a prefix demotion), pairs of unchanged documents
// change ratio; where a demotion only moves a document's postings to an identical copy, none does. A pass interrupted half way leaves the vanished documents in place;
// resumed, it applies only what the interrupted pass had not and ends at the same index.
//
// Reviewed differences: images.parquet's conversations take their stored turns from the dump (Overgo does not read the
// file as records). BM25 matches the reference to the six decimals it publishes, not bit for bit: the port does every
// float64 operation in the reference's order with one rounding each, but math.Log is Go's and Python's math.log is the
// C library's, and the two differ in the last bit for some arguments (3 of golden m2's 524 idf values, which moves 239
// of its 6,418 ratios at or above the floor by at most 3.7e-16 of their value, measured once against the reference's
// own bm25.py). requireDecidedDecimals holds every published ratio farther from a six-decimal rounding boundary than
// that difference can reach.
func TestIncrementalLexicalScoresMatchTheM2Rebuild(t *testing.T) {
	t.Parallel()
	root, files := readReferenceIntake(t)
	registry := referenceRegistry(t, files)
	references := readEvalReference(t)
	corpus := filepath.Join(root, filepath.FromSlash(referenceCorpus))
	sources := referenceTextSources(t, files)
	parquet := parquetLexicalUnits(t, files, registry)
	settings := readLexicalSettings(t)
	conversationsOf := func(sources []PanelSource) map[string]referenceConversation {
		return testcheck.Must(testcheck.Must(ingestReferenceSources(corpus, sources))(t).cleanedConversations(registry))(t)
	}
	unitsOf := func(conversations map[string]referenceConversation) []lexicalUnit {
		units := append(exactEligibility(conversations, references).lexicalUnits(), parquet...)
		slices.SortFunc(units, func(left, right lexicalUnit) int { return strings.Compare(left.id, right.id) })
		return units
	}
	build := func(units []lexicalUnit) *lexicalIndex {
		index := newLexicalIndex()
		index.pass(units, true)
		return index
	}

	m2Conversations := conversationsOf(sources)
	m2 := unitsOf(m2Conversations)
	clean := build(m2)
	m2State := readLexicalState(clean, settings)
	for _, table := range []string{"lexical_doc", "posting", "term_df"} {
		requirePinnedTable(t, table, m2State.tables[table])
	}
	sameRows(t, "near_candidate lexical", lexicalCandidateRows(m2State.pairs), readReferenceNearCandidates(t))
	requireDecidedDecimals(t, m2State.pairs, settings)
	if len(m2) != len(m2State.tables["lexical_doc"]) || len(m2State.pairs) == 0 {
		t.Fatalf("%d units made %d documents and %d pairs", len(m2), len(m2State.tables["lexical_doc"]), len(m2State.pairs))
	}

	byOrder := slices.Clone(m2)
	slices.Reverse(byOrder)
	growing := newLexicalIndex()
	first := growing.pass(byOrder[:len(byOrder)/2], true)
	second := growing.pass(m2, true)
	if len(first.retracted)+len(second.retracted) != 0 || len(first.applied)+len(second.applied) != len(m2) {
		t.Errorf("adding the units in two passes retracted %v and applied %d of %d", slices.Concat(first.retracted, second.retracted), len(first.applied)+len(second.applied), len(m2))
	}
	requireSameLexicalState(t, "added in two passes", readLexicalState(growing, settings), m2State)

	kept := func(conversations map[string]referenceConversation, id string) bool {
		exact := exactEligibility(conversations, references)
		return exact.dupOf[id] == "" && exact.prefixOf[id] == ""
	}
	plain := func(conversations map[string]referenceConversation) referenceConversation {
		for _, unit := range m2 {
			conversation, found := conversations[unit.id]
			last := len(conversation.cleaned) - 1
			if found && !conversation.evalHeld() && last > 0 && conversation.cleaned[last].Role == "assistant" && conversation.cleaned[last].Kind == dataset.TurnText &&
				!slices.ContainsFunc(conversation.cleaned, func(turn dataset.ReferenceTurn) bool { return turn.Kind != dataset.TurnText }) {
				return conversation
			}
		}
		t.Fatal("golden m2 keeps no plain training conversation")
		return referenceConversation{}
	}
	plantedID := func(label string) string {
		digest := sha256.Sum256([]byte(label))
		return hex.EncodeToString(digest[:])
	}
	priority := slices.MaxFunc(sources, func(left, right PanelSource) int { return cmp.Compare(left.Priority, right.Priority) }).Priority + 1
	changes := []struct {
		name   string
		change func() map[string]referenceConversation
	}{
		{"edited", func() map[string]referenceConversation {
			conversations := maps.Clone(m2Conversations)
			target := plain(conversations)
			cleaned := slices.Clone(target.cleaned)
			cleaned[len(cleaned)-1].Text += " Edited with a lighthouse."
			conversations[target.id] = testcheck.Must(cleanedConversation(target.id, target.primarySource, target.priority, cleaned))(t)
			return conversations
		}},
		{"deleted", func() map[string]referenceConversation {
			conversations := maps.Clone(m2Conversations)
			delete(conversations, plain(conversations).id)
			return conversations
		}},
		{"demoted to a duplicate", func() map[string]referenceConversation {
			conversations := maps.Clone(m2Conversations)
			target := plain(conversations)
			copied := testcheck.Must(cleanedConversation(plantedID("duplicate"), "planted.jsonl", priority, target.cleaned))(t)
			conversations[copied.id] = copied
			if kept(conversations, target.id) || !kept(conversations, copied.id) {
				t.Fatalf("the higher-priority copy of %s did not demote it", target.id)
			}
			return conversations
		}},
		{"demoted to a prefix", func() map[string]referenceConversation {
			conversations := maps.Clone(m2Conversations)
			target := plain(conversations)
			longer := slices.Concat(target.cleaned, []dataset.ReferenceTurn{{Role: "user", Kind: dataset.TurnText, Text: "And after that?"}, {Role: "assistant", Kind: dataset.TurnText, Text: "Then the harbour lights come on."}})
			extended := testcheck.Must(cleanedConversation(plantedID("prefix"), "planted.jsonl", 0, longer))(t)
			conversations[extended.id] = extended
			if kept(conversations, target.id) {
				t.Fatalf("the longer conversation did not make %s a prefix", target.id)
			}
			return conversations
		}},
		{"source priority lowered", func() map[string]referenceConversation {
			lowered := slices.Clone(sources)
			for index := range lowered {
				if lowered[index].Path == "conv-legacy.jsonl" {
					lowered[index].Priority = 0
				}
			}
			return conversationsOf(lowered)
		}},
	}
	for _, change := range changes {
		after := unitsOf(change.change())
		want := unitChanges(m2, after)
		if len(want.retracted) == 0 {
			t.Fatalf("%s: the change retracts no document", change.name)
		}
		rebuilt := readLexicalState(build(after), settings)

		incremental := build(m2)
		clear(incremental.writes)
		done := incremental.pass(after, true)
		if !slices.Equal(done.retracted, want.retracted) || !slices.Equal(done.applied, want.applied) {
			t.Errorf("%s: the pass retracted %v and applied %v; the units that came and went are %v and %v", change.name, done.retracted, done.applied, want.retracted, want.applied)
		}
		writes := 0
		for _, id := range want.retracted {
			writes += len(clean.documents[id].terms)
		}
		for _, id := range want.applied {
			writes += len(incremental.documents[id].terms)
		}
		touched := slices.Compact(slices.Sorted(slices.Values(slices.Concat(want.retracted, want.applied))))
		if wrote := slices.Sorted(maps.Keys(incremental.writes)); !slices.Equal(wrote, touched) || sumValues(incremental.writes) != writes {
			t.Errorf("%s: postings written %d times on %v; want %d writes on the changed %v alone", change.name, sumValues(incremental.writes), wrote, writes, touched)
		}
		state := readLexicalState(incremental, settings)
		requireSameLexicalState(t, change.name, state, rebuilt)
		moved := 0
		for key, ratio := range state.pairs {
			if !slices.Contains(touched, key[0]) && !slices.Contains(touched, key[1]) && m2State.pairs[key] != ratio {
				moved++
			}
		}
		statisticsMoved := len(incremental.documents) != len(clean.documents) || incremental.totalLength != clean.totalLength ||
			!slices.Equal(state.tables["term_df"], m2State.tables["term_df"])
		if statisticsMoved != (moved > 0) {
			t.Errorf("%s: %d pairs of unchanged documents changed ratio, the corpus statistics moved: %v", change.name, moved, statisticsMoved)
		}

		resumed := build(m2)
		interrupted := resumed.pass(after[:len(after)/2], false)
		for _, id := range slices.DeleteFunc(slices.Clone(want.retracted), func(id string) bool { return slices.Contains(want.applied, id) }) {
			if _, indexed := resumed.documents[id]; !indexed {
				t.Errorf("%s: the interrupted pass removed the vanished %s, which only a complete pass may", change.name, id)
			}
		}
		continued := resumed.pass(after, true)
		if slices.ContainsFunc(continued.applied, func(id string) bool { return slices.Contains(interrupted.applied, id) }) ||
			!slices.Equal(slices.Sorted(slices.Values(slices.Concat(interrupted.applied, continued.applied))), want.applied) {
			t.Errorf("%s: interrupted then resumed applied %v then %v; want %v once", change.name, interrupted.applied, continued.applied, want.applied)
		}
		requireSameLexicalState(t, change.name+", interrupted and resumed", readLexicalState(resumed, settings), rebuilt)
	}
}

// lexicalRatioRoundings counts the float64 roundings that can part this port's ratio from the reference's, both
// computations together. A score's terms take the same arguments to log on both sides (exact integers through the same
// operations), so they part at log, which errs by under one ulp, two roundings, and then at the products by tf and by
// k1 + 1 and the quotient by the (identical) denominator: five roundings on a term's path, and queryTerms - 1 more in
// the sum, so queryTerms + 4 on each side. A ratio is one score over another and one quotient.
func lexicalRatioRoundings(queryTerms int) int {
	score := queryTerms + 4
	return 2 * (score + score + 1)
}

// requireDecidedDecimals fails at a ratio that lies within MixedRoundingBound of lexicalRatioRoundings roundings of a
// six-decimal rounding boundary: there the reference's float64 could write the other six decimals, and an equal row
// would not show the port computes what the reference does. The ratios' terms are positive, so the magnitude the bound
// scales is the ratio.
func requireDecidedDecimals(t *testing.T, pairs map[[2]string]float64, settings lexicalSettings) {
	t.Helper()
	scale := new(big.Rat).SetInt64(1_000_000)
	for key, ratio := range pairs {
		scaled := new(big.Rat).Mul(new(big.Rat).SetFloat64(ratio), scale)
		boundary := new(big.Rat).Add(new(big.Rat).SetInt(new(big.Int).Quo(scaled.Num(), scaled.Denom())), big.NewRat(1, 2))
		distance, _ := new(big.Rat).Quo(new(big.Rat).Abs(new(big.Rat).Sub(scaled, boundary)), scale).Float64()
		if bound := testcheck.MixedRoundingBound(0, lexicalRatioRoundings(settings.queryTerms), ratio); distance <= bound {
			t.Errorf("pair %v: ratio %v lies %g from a six-decimal boundary, within the %g the reference's float64 may differ by", key, ratio, distance, bound)
		}
	}
}

// sumValues is the sum of a count map's values.
func sumValues(counts map[string]int) int {
	total := 0
	for _, count := range counts {
		total += count
	}
	return total
}

// rows are the lexical tables as dump rows (store.py lexical_state): lexical_doc, posting and term_df.
func (index *lexicalIndex) rows() map[string][]string {
	tables := map[string][]string{}
	for id, document := range index.documents {
		tables["lexical_doc"] = append(tables["lexical_doc"], dumpRow(map[string]any{"conv_id": id, "length": int64(document.length)}))
		for _, posting := range document.terms {
			tables["posting"] = append(tables["posting"], dumpRow(map[string]any{"conv_id": id, "term": posting.term, "tf": int64(posting.tf)}))
		}
	}
	for term, holders := range index.postings {
		tables["term_df"] = append(tables["term_df"], dumpRow(map[string]any{"df": int64(len(holders)), "term": term}))
	}
	for _, rows := range tables {
		slices.Sort(rows)
	}
	return tables
}

// lexicalCandidateRows are lexical pairs as the near_candidate columns they set: a, b and the ratio written with six
// decimals (candidates.py f"{ratio:.6f}").
func lexicalCandidateRows(pairs map[[2]string]float64) []string {
	var rows []string
	for key, ratio := range pairs {
		rows = append(rows, dumpRow(map[string]any{"a": key[0], "b": key[1], "lexical": strconv.FormatFloat(ratio, 'f', 6, 64)}))
	}
	slices.Sort(rows)
	return rows
}

// lexicalUnits are term-df's units for the exact stages' result (df.py units, store.py kept_clean_hashes): every
// conversation with neither dup_of nor prefix_of, with its clean hash and the texts of its cleaned user and assistant
// text turns.
func (exact referenceExact) lexicalUnits() []lexicalUnit {
	var units []lexicalUnit
	for id, conversation := range exact.conversations {
		if exact.dupOf[id] == "" && exact.prefixOf[id] == "" {
			units = append(units, conversationLexicalUnit(conversation))
		}
	}
	return units
}
