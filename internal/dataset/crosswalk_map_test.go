package dataset

import "overgo/internal/artifact"

// The crosswalk binds the pinned Python reference pipeline (combine_sharegpt) to its Go owners: one entry per
// reference stage, contract and entry point, each with its SPEC section, the reference code it ports, the one Go
// package and symbol that owns it (an existing one, or the package that will own it), and how its port is compared
// with the reference's golden data. It is data the bind and intake steps read; nothing here runs a stage, so the map
// lives beside its tests: the first port whose production code reads it moves it out with that caller.

// The pin the crosswalk is bound to: the reference commit that holds fixtures/qualification_pin.json, the reviewed code
// commit that pin names, and the SHA-256 of the docs/SPEC.md it names. testdata/combine_sharegpt_pin.json is that pin
// without its baseline review notes.
const (
	CrosswalkReference        = "combine_sharegpt"
	CrosswalkPinCommit        = "476a6f08fce7fc7ff4070a0f8f5f0ebf95bc6149"
	CrosswalkReviewedCommit   = "6dfb8ff66519282cc8481f4372b9642a34d47827"
	CrosswalkSpecificationSHA = "194542c41b2e113bafac9ba3f80f7eb46808f8c8287285e0285e791920f0e945"
)

// CrosswalkKind says what a reference entry is.
type CrosswalkKind uint8

const (
	// CrosswalkMapStage is a registered map stage of the reference (SPEC §6).
	CrosswalkMapStage CrosswalkKind = iota + 1
	// CrosswalkReduceStage is a registered reduce stage of the reference (SPEC §6).
	CrosswalkReduceStage
	// CrosswalkContract is a cross-stage contract of the SPEC: a canonical form, an identity, the store, a rule.
	CrosswalkContract
	// CrosswalkEntryPoint is a reference command that is not a stage.
	CrosswalkEntryPoint
)

// OwnerState says whether a Go owner exists.
type OwnerState uint8

const (
	// OwnerExists names a declared Go symbol that already does part or all of the job.
	OwnerExists OwnerState = iota + 1
	// OwnerToMake names the package that will own the job; no symbol does it yet.
	OwnerToMake
)

// GoOwner is one Go place. Package is module-relative (internal/evaluation). Symbol is a declared name, Type.Method
// for a method; it is empty for an owner to make. Bound holds the symbol itself where internal/dataset may import its
// package (internal/dataset and internal/artifact), so the compiler keeps the name honest; every other symbol is
// resolved against the tree by the wholetree check. Lacks says what the owner lacks for this contract, or, for one to
// make, what it must do.
type GoOwner struct {
	Package string
	Symbol  string
	Bound   any
	State   OwnerState
	Lacks   string
}

// ComparisonKind is how a port is held to the reference.
type ComparisonKind uint8

const (
	// CompareExact holds the port's output byte for byte (or row for row) to the fixture.
	CompareExact ComparisonKind = iota + 1
	// CompareNumerical holds decimal values within a tolerance the reference declares and everything else exactly.
	CompareNumerical
	// CompareReviewedDifference records a behaviour the port deliberately does not reproduce, with the reason.
	CompareReviewedDifference
)

// DeclaredTolerance is a tolerance the reference itself declares: its value, the file and line that declare it (in the
// reference repository at CrosswalkPinCommit), the text on that line, and the SPEC section that states the rule.
type DeclaredTolerance struct {
	Value   string
	File    string
	Line    int
	Text    string
	Section string
}

// The reference's declared tolerances; a numerical comparison names one of these and no other.
var (
	// GoldenEntryTolerance is the per-stage golden harness's rule: rows matched by primary key, values equal or both
	// decimal strings within 1e-5.
	GoldenEntryTolerance = &DeclaredTolerance{Value: "1e-5", File: "combine_sharegpt/golden.py", Line: 44, Text: "TOLERANCE = Fraction(1, 10**5)", Section: "§9"}
	// MilestoneTolerance is the milestone-2 and milestone-3 golden runs' rule: the dump and exports compared, decimal
	// strings within 1e-5.
	MilestoneTolerance = &DeclaredTolerance{Value: "1e-5", File: "tests/e2e/golden_m2.py", Line: 35, Text: "TOLERANCE = 1e-5", Section: "§17"}
	// CalibrationExampleTolerance holds the corrected-rate worked examples.
	CalibrationExampleTolerance = &DeclaredTolerance{Value: "1e-9", File: "docs/SPEC.md", Line: 461, Text: "Worked examples (to 1e-9):", Section: "§14"}
	// PhraseExampleTolerance holds the log-odds z worked examples.
	PhraseExampleTolerance = &DeclaredTolerance{Value: "1e-9", File: "docs/SPEC.md", Line: 915, Text: "Worked examples (to 1e-9):", Section: "§20"}
)

// DeclaredTolerances lists every declared tolerance.
func DeclaredTolerances() []*DeclaredTolerance {
	return []*DeclaredTolerance{GoldenEntryTolerance, MilestoneTolerance, CalibrationExampleTolerance, PhraseExampleTolerance}
}

// FixtureRef names a pinned file by its path in the reference repository and its SHA-256: a golden file as the pin's
// inventory names it, or docs/SPEC.md under the pin's specification digest.
type FixtureRef struct {
	Path   string
	SHA256 string
}

// SpecificationFixture is docs/SPEC.md as the pin names it, for the worked examples the SPEC prints.
var SpecificationFixture = FixtureRef{Path: "docs/SPEC.md", SHA256: CrosswalkSpecificationSHA}

// Comparison is one way a port is held to the reference.
type Comparison struct {
	Kind      ComparisonKind
	Fixtures  []FixtureRef
	Tolerance *DeclaredTolerance
	Reason    string
}

// CrosswalkEntry binds one reference stage, contract or entry point. Name is the reference's stage name, else a
// contract or command name. Reference is the reference code it ports. Reuses are existing Go readers, statistics and
// storage the port must use rather than duplicate. Duplicates are other Go places that already do the owner's job; the
// owner survives. Unpinned says what of the entry no pinned golden file holds, when something does not.
type CrosswalkEntry struct {
	Name        string
	Kind        CrosswalkKind
	Section     string
	Reference   string
	Owner       GoOwner
	Reuses      []GoOwner
	Duplicates  []GoOwner
	Comparisons []Comparison
	Unpinned    string
}

// FirstTextFixture is the first reader's fixture: the raw source bytes, the configuration that names it, the stage
// entry holding its expected rows and exclusions, and those rows' counts as the entry holds them for this source.
type FirstTextFixture struct {
	Source        FixtureRef
	Configuration FixtureRef
	ExpectedRows  FixtureRef
	Exclusions    FixtureRef
	Occurrences   int
	Excluded      map[string]int
}

const (
	curationPackage = "internal/curation"
	datasetPackage  = "internal/dataset"
	artifactPackage = "internal/artifact"
)

func toMake(pkg, lacks string) GoOwner {
	return GoOwner{Package: pkg, State: OwnerToMake, Lacks: lacks}
}

func existing(pkg, symbol, lacks string) GoOwner {
	return GoOwner{Package: pkg, Symbol: symbol, State: OwnerExists, Lacks: lacks}
}

func bound(pkg, symbol string, value any, lacks string) GoOwner {
	return GoOwner{Package: pkg, Symbol: symbol, Bound: value, State: OwnerExists, Lacks: lacks}
}

func exact(fixtures ...FixtureRef) Comparison {
	return Comparison{Kind: CompareExact, Fixtures: fixtures}
}

func numerical(tolerance *DeclaredTolerance, fixtures ...FixtureRef) Comparison {
	return Comparison{Kind: CompareNumerical, Fixtures: fixtures, Tolerance: tolerance}
}

func reviewed(reason string, fixtures ...FixtureRef) Comparison {
	return Comparison{Kind: CompareReviewedDifference, Fixtures: fixtures, Reason: reason}
}

// entryRows is a stage's isolated golden entry, compared by the harness's own rule.
func entryRows(fixtures ...FixtureRef) Comparison {
	return numerical(GoldenEntryTolerance, fixtures...)
}

// CrosswalkFirstTextFixture is the first text fixture: part-c.jsonl, a ShareGPT JSON Lines source of the per-stage
// golden corpus whose 101 records give 93 occurrences and 8 exclusions under 6 reasons. Its 50967 bytes, and the
// 142129-byte ingest entry, stay in the reference repository and are bound here by digest.
func CrosswalkFirstTextFixture() FirstTextFixture {
	return FirstTextFixture{
		Source:        FixtureRef{Path: "fixtures/golden/stages/corpus/part-c.jsonl", SHA256: "dddb1857a5d957335448bd91b149d98395ffce2c2d31d601b677c439f95ccefc"},
		Configuration: FixtureRef{Path: "fixtures/golden/stages/config.yaml", SHA256: "02a46f4c8ebe00883d68e68e9ccdf965e1189d804513661e52931f10d983b8b0"},
		ExpectedRows:  FixtureRef{Path: "fixtures/golden/stages/entries/000-ingest.jsonl.gz", SHA256: "80379a7f2af7c7230a782738edc4f1646fb14b252f9dfd4822b2f0b3a6dfad1d"},
		Exclusions:    FixtureRef{Path: "fixtures/golden/m1/dump/quarantine.jsonl", SHA256: "bf324221156537c3fea0c20be33d0b84007512f6eef694147cd13c1aec131ce6"},
		Occurrences:   93,
		Excluded: map[string]int{
			"invalid-utf8": 1, "later-system-message": 1, "media-placeholder-mismatch": 1, "nul-byte": 1,
			"too-deeply-nested": 3, "unknown-role": 1,
		},
	}
}

// Crosswalk is the map: every stage the reference registers, every SPEC contract that spans stages, and every
// reference command that is not a stage.
func Crosswalk() []CrosswalkEntry {
	stagesRule := toMake(curationPackage, "the stage runner: map and reduce stages over declared inputs, pending units by input and config hash, retraction of vanished units, the per-stage ledger and error budget")
	return []CrosswalkEntry{
		// Contracts (SPEC §1-§9, §13, §14).
		{
			Name: "canonical-text", Kind: CrosswalkContract, Section: "§1", Reference: "combine_sharegpt/canon.py canonical_text",
			Owner:       bound(artifactPackage, "RecordText", recordTextSymbol, "invalid UTF-8 refused, CRLF and a lone CR made LF, then NFC; the reader (ReferenceSource.Read) puts every mapped text through it, and the common-format importer calls the reader"),
			Reuses:      []GoOwner{existing("internal/unicodenorm", "NFC", "NFC under Unicode 16, the reference's unidata_version; it keeps invalid bytes as boundaries, which RecordText refuses before it")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/dump/message.jsonl", SHA256: "93628deedb7b1e97cdf88574e0da5e34ecf81c8c26a21923f12f84a5fa590ae4"}, FixtureRef{Path: "fixtures/golden/m1/dump/clean_message.jsonl", SHA256: "239e95ac1d3ae3bbcf4f6a0fe8ac839ef8c29d4cc4a44757608f5fce8cb2e051"})},
			Unpinned:    "fixtures/spec/text_vectors.json lies outside the pin's golden inventory; internal/artifact/testdata/combine_sharegpt_identity.tar.gz carries it under the reference commit's digest",
		},
		{
			Name: "canonical-json", Kind: CrosswalkContract, Section: "§1", Reference: "combine_sharegpt/canon.py canonical_json, parse_json",
			Owner:       bound(artifactPackage, "EncodeRecordJSON", encodeRecordJSONSymbol, "keys by code point, raw UTF-8 with only the mandatory escapes, source number text kept, computed floats refused; ParseRecordJSON reads source JSON keeping number text and refuses an escaped lone surrogate as it parses, where the reference quarantines it later as invalid-text or invalid-extra; the depth a source record may nest to is the reader's (too-deeply-nested)"),
			Reuses:      []GoOwner{bound(artifactPackage, "JSONID", jsonIDSymbol, "Overgo's artifact identity (encoding/json, which escapes <, > and &, and U+2028), kept apart from the reference's record identities")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/dump/record_extra.jsonl", SHA256: "62c6b7698b28187c3426defd93a0fe055766f471947d0418343d76cf3ef86061"}, FixtureRef{Path: "fixtures/golden/m1/dump/occurrence_tool.jsonl", SHA256: "9b693aa31b28000068e247d514c37ed889ea5d8a9f802c8d268bfef8118942a0"}, FixtureRef{Path: "fixtures/golden/m1/export/manifest.json", SHA256: "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96"})},
			Unpinned:    "fixtures/spec/json_vectors.json lies outside the pin's golden inventory; internal/artifact/testdata/combine_sharegpt_identity.tar.gz carries it under the reference commit's digest",
		},
		{
			Name: "identities", Kind: CrosswalkContract, Section: "§2", Reference: "combine_sharegpt/canon.py record_id, clean_hash, prefix_hashes, text_hash",
			Owner:       bound(artifactPackage, "ConversationHash", conversationHashSymbol, "record id and clean hash are one rule, beside RecordTextHash; a turn's kind, tool name, call id and payload come as the reader gives them (media by payload digest), and a clean hash is of turns without payloads, as the reference's clean stage reads them back from its store; ConversationPrefixHashes waits beside its test in internal/artifact/record_identity_port_test.go for the clean stage, its caller"),
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/dump/conversation.jsonl", SHA256: "9b729abc477a9278261c06ba0517f9b8ae754a04907342f504014f1dbc00dd27"}, FixtureRef{Path: "fixtures/golden/m1/dump/conversation_prefix.jsonl", SHA256: "02069843471cbabf49e84bd13e1f2efbeda7afe4523336397eea8b17964274ba"}, FixtureRef{Path: "fixtures/golden/m1/dump/message.jsonl", SHA256: "93628deedb7b1e97cdf88574e0da5e34ecf81c8c26a21923f12f84a5fa590ae4"}, FixtureRef{Path: "fixtures/golden/m1/dump/clean_message.jsonl", SHA256: "239e95ac1d3ae3bbcf4f6a0fe8ac839ef8c29d4cc4a44757608f5fce8cb2e051"})},
			Unpinned:    "fixtures/spec/id_vectors.json lies outside the pin's golden inventory; internal/artifact/testdata/combine_sharegpt_identity.tar.gz carries it under the reference commit's digest; its source_records case maps ShareGPT records, which intake/reader ports",
		},
		{
			Name: "hash-derived-choice", Kind: CrosswalkContract, Section: "§3", Reference: "combine_sharegpt/split.py select_partition, uniform, chosen",
			Owner:       toMake(artifactPackage, "SelectHashPartition: the weighted SHA-256 partition rule (Overgo's selectPartition, deleted from internal/dataset/split.go in 9ec874a92) with its partition refusals, beside HashUniform and HashChosen; the groups a split assigns (related links and verified near pairs) are the splits step's; ported beside its test in internal/artifact/record_identity_port_test.go, it moves into production with the split stage, its first caller"),
			Reuses:      []GoOwner{bound(datasetPackage, "SplitOf", splitOfSymbol, "builds memberships, views and the split document from records already partitioned")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/train.jsonl", SHA256: "2c133119362d06aef90e6b0a572c48d389a288a908f558ed634515df42d3dfa0"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/validation.jsonl", SHA256: "ce01b9717bcc0c8434aec47a538943ecd64d57df17233d5122c8725993d42cb6"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/test.jsonl", SHA256: "63364522458685766529e4b76df1e97750dca3928bffa8db31a09df679b73447"}, FixtureRef{Path: "fixtures/golden/m1/export/manifest.json", SHA256: "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96"})},
			Unpinned:    "fixtures/spec/split_vectors.json and uniform_vectors.json lie outside the pin's golden inventory; internal/artifact/testdata/combine_sharegpt_identity.tar.gz carries them under the reference commit's digest",
		},
		{
			Name: "store-and-dump", Kind: CrosswalkContract, Section: "§4", Reference: "combine_sharegpt/store.py and dump.py; python -m combine_sharegpt dump",
			Owner:       existing("internal/overgodb", "Store", "Overgo's single-writer document store with its own lock; lacks the reference's relational tables and the canonical dump (one sorted canonical-JSON file per table, _at columns, ledger and vector indexes left out)"),
			Duplicates:  []GoOwner{existing("internal/objectstore", "Store", "a second content-addressed byte store under the store root beside overgodb's unexported blobStore; media bytes go to objectstore.Store, and the port adds no third")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/dump/meta.jsonl", SHA256: "f063ca5a012b3b23503a59f0f7330fd1e5bec73fe8574826973dd22ed7a6c31f"}, FixtureRef{Path: "fixtures/golden/m1/dump/source.jsonl", SHA256: "f7156f43aca3ecb972d4b11feac899d3c8c4bafe4f1b94361be35f4960f586f5"}, FixtureRef{Path: "fixtures/golden/m1/dump/media.jsonl", SHA256: "e953966c58706b823533cdc41ced133c63e9e56a51074ff86978aad9ebebf37d"})},
		},
		{
			Name: "configuration", Kind: CrosswalkContract, Section: "§5", Reference: "combine_sharegpt/config.py",
			Owner: toMake(curationPackage, "the one YAML file validated before any stage: unknown and missing keys named by path, data_root, sources with use and terms, per-stage keys and config hashes, decimal-string fractions, model roles distinct"),
			Comparisons: []Comparison{
				exact(FixtureRef{Path: "fixtures/golden/stages/config.yaml", SHA256: "02a46f4c8ebe00883d68e68e9ccdf965e1189d804513661e52931f10d983b8b0"}, FixtureRef{Path: "fixtures/golden/stages/embed-text-stub_templates.yaml", SHA256: "a06d98702ab4beec7bb334dbd2153585e37da5725c0f4280a4135590bcff0624"}, FixtureRef{Path: "fixtures/golden/stages/embed-media-stub_templates.yaml", SHA256: "a06d98702ab4beec7bb334dbd2153585e37da5725c0f4280a4135590bcff0624"}, FixtureRef{Path: "fixtures/golden/stages/export-pairs-template.yaml", SHA256: "6616717dcd1975e606a8897a59b36a7ddfa27c28241c95651b2a10fa6ae2483f"}, FixtureRef{Path: "fixtures/golden/stages/phrase-accept-overrides.yaml", SHA256: "f8d79bc97a12533a7594ddee087e44d2073f01461e9145f7ee019fdb6954ec79"}),
				exact(FixtureRef{Path: "fixtures/golden/m2/dump/threshold.jsonl", SHA256: "94604833da75a1dff5540311c1abe58ebf299476504cd0e0c8959b543ed1ef01"}),
			},
		},
		{
			Name: "stage-runtime", Kind: CrosswalkContract, Section: "§6", Reference: "combine_sharegpt/stage.py; python -m combine_sharegpt run, stages, <stage>",
			Owner:  stagesRule,
			Reuses: []GoOwner{existing("internal/runrecord", "StageReceipt", "Overgo's stage receipt binds a node's inputs, outputs and attempt; it lacks per-unit pending state (stage_done) and the reduce stage's input-set and output digests")},
			Comparisons: []Comparison{
				entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/000-ingest.jsonl.gz", SHA256: "80379a7f2af7c7230a782738edc4f1646fb14b252f9dfd4822b2f0b3a6dfad1d"}),
				reviewed("code versions are not compared: the reference hashes its Python modules' sources (§6) and its dumps leave the ledger out (§4, §9), so Overgo keys reuse on its own code identity", FixtureRef{Path: "fixtures/golden/m1/dump/meta.jsonl", SHA256: "f063ca5a012b3b23503a59f0f7330fd1e5bec73fe8574826973dd22ed7a6c31f"}),
			},
		},
		{
			Name: "run-report", Kind: CrosswalkContract, Section: "§7", Reference: "combine_sharegpt/report.py",
			Owner: toMake("internal/runrecord", "per-stage status, records in, out and excluded, exclusions by source and reason, calls made and reused, override"),
			Comparisons: []Comparison{
				reviewed("wall time, records per second and peak memory are measurements of the machine, and no golden file holds a run report; the counts it reports are compared through the stage entries' rows", FixtureRef{Path: "fixtures/golden/stages/entries/000-ingest.jsonl.gz", SHA256: "80379a7f2af7c7230a782738edc4f1646fb14b252f9dfd4822b2f0b3a6dfad1d"}),
			},
		},
		{
			Name: "golden-harness", Kind: CrosswalkContract, Section: "§9", Reference: "combine_sharegpt/golden.py; python -m combine_sharegpt golden <dir> <entry> --check|--run|--list",
			Owner:       toMake(datasetPackage, "apply entries 0..k-1 to an empty state with entry k's tape, compare by table primary key with decimal strings within the declared tolerance, name the first difference by table, key and column"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/vectors/caches.jsonl.gz", SHA256: "bceb90ffc51b6cafb9d1d520751876837f66b1e457e1f7da7e3f1634be04e08d"}, FixtureRef{Path: "fixtures/golden/stages/media/06/06e73067f6cdd9ddce211421f87a7aab7c68a94a467d1110ce8730502543655e", SHA256: "06e73067f6cdd9ddce211421f87a7aab7c68a94a467d1110ce8730502543655e"}, FixtureRef{Path: "fixtures/golden/stages/media/71/7165ec3be061450685c2a8c65d98d03fdf49b49759d05bf517725ff7fb7476d0", SHA256: "7165ec3be061450685c2a8c65d98d03fdf49b49759d05bf517725ff7fb7476d0"}, FixtureRef{Path: "fixtures/golden/stages/media/85/85f12487ab3ffec44efe9b569ed7ab6aa051ffab0e837434b2aba32bc18a75ef", SHA256: "85f12487ab3ffec44efe9b569ed7ab6aa051ffab0e837434b2aba32bc18a75ef"}, FixtureRef{Path: "fixtures/golden/stages/media/8f/8f851768e75dfeafdad4f9d9b5c67ae7538e5fc46f8536388761a16bc732da9b", SHA256: "8f851768e75dfeafdad4f9d9b5c67ae7538e5fc46f8536388761a16bc732da9b"}, FixtureRef{Path: "fixtures/golden/stages/media/a7/a725e704df43241026e17c30c5a14bda69d0692eac6b29119b56c7d72d7a5d3d", SHA256: "a725e704df43241026e17c30c5a14bda69d0692eac6b29119b56c7d72d7a5d3d"}, FixtureRef{Path: "fixtures/golden/stages/media/af/af4782f7397382fec76756645a8ce81e9541d6792e478ab057a02fffa0ad7503", SHA256: "af4782f7397382fec76756645a8ce81e9541d6792e478ab057a02fffa0ad7503"}, FixtureRef{Path: "fixtures/golden/stages/media/d1/d181176c4cb64007a2cb2d9d30fd00e74b97853a71f2597efffef46ed6c7b0e4", SHA256: "d181176c4cb64007a2cb2d9d30fd00e74b97853a71f2597efffef46ed6c7b0e4"}, FixtureRef{Path: "fixtures/golden/stages/media/fc/fc88ca8654e9d4f7f7a50cad1ca20ab971ce7ff89669bd132d57f7217b098b36", SHA256: "fc88ca8654e9d4f7f7a50cad1ca20ab971ce7ff89669bd132d57f7217b098b36"})},
		},
		{
			Name: "model-calls", Kind: CrosswalkContract, Section: "§13", Reference: "combine_sharegpt/model/client.py and record.py",
			Owner: existing("internal/evaluation", "readRecording", "the evaluation memo's recording, read through a reader alone, so offline replay holds no model or client and an unrecorded call is missing evidence; the reference's call key, the binding of each pinned model name to its fixture definition, import by key and replay sit beside TestBoundModelReplayRefusesMissingOrMismatchedRecordings in internal/evaluation/model_calls_port_test.go until a curation stage makes a model call; response validation (validate.py), the in-flight join of one key (CallBook) and live calls port with that stage"),
			Comparisons: []Comparison{
				exact(FixtureRef{Path: "fixtures/golden/m1/dump/model_call.jsonl", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}, FixtureRef{Path: "fixtures/golden/m4/calls.json", SHA256: "9b66c2a35a05ef6717d964efb07a682267b743cd4658ba602abec3c35da02577"}, FixtureRef{Path: "fixtures/golden/m5/calls.json", SHA256: "c9644fac02557c602d97c22bf8ec9caea3d7ac639964d0d9eba4d87d7a71f88f"}),
				exact(FixtureRef{Path: "fixtures/golden/stages/entries/007-near-calibrate.jsonl.gz", SHA256: "fee5c5edb0decedfad4b66b56f7e0ec7b554dc190dc33380e521bbfc827bae0d"}, FixtureRef{Path: "fixtures/golden/stages/entries/009-related-groups.jsonl.gz", SHA256: "6de902ae1034a6bf646484ca21139597b258c3e0a1830c277fa34e549b044fdc"}, FixtureRef{Path: "fixtures/golden/stages/entries/020-deslop-validity.jsonl.gz", SHA256: "38b376782401ba281cd364b3ef35ea81d2174ce1249dbd6b7abe60b843d8a622"}, FixtureRef{Path: "fixtures/golden/stages/entries/021-deslop-rewrite.jsonl.gz", SHA256: "71c2b8c57483d4dcf70a629d172df011abd8646f12d4267aaa12e35a1779b7ff"}, FixtureRef{Path: "fixtures/golden/stages/entries/025-system-leakage.jsonl.gz", SHA256: "98d95e147eb7410345a23e5a9473d4288138f34d3e8f584c5438566480972919"}, FixtureRef{Path: "fixtures/golden/stages/entries/026-system-prompt.jsonl.gz", SHA256: "523af82c2cee447fb40b3c3cc3f5dacfa94ba5073820bbfa2fc1fe67943d3621"}, FixtureRef{Path: "fixtures/golden/stages/entries/027-token-counts.jsonl.gz", SHA256: "f9d0c3289a616a356625a50643f8a2601f379ac450e5bf264b295381e2b00b9c"}, FixtureRef{Path: "fixtures/golden/stages/entries/031-retrieval-measure.jsonl.gz", SHA256: "1f202c601b04472f82c7f4d099aa584607cda47a6d348741639df795837e94f2"}),
				reviewed("the reference's models.<role>.replay flag chooses at run time whether an unrecorded key fails or calls the server; Overgo's offline replay is a recording read through a reader, built with no client, so it has no flag and cannot call", FixtureRef{Path: "fixtures/golden/stages/config.yaml", SHA256: "02a46f4c8ebe00883d68e68e9ccdf965e1189d804513661e52931f10d983b8b0"}),
			},
		},
		{
			Name: "calibration-statistics", Kind: CrosswalkContract, Section: "§14", Reference: "combine_sharegpt/calibration/estimate.py, select.py choose_threshold, binding, resolve_thresholds",
			Owner:  toMake(datasetPackage, "JudgeCorrectedRate, ThresholdRule.Choose, CalibrationBinding and ThresholdEvidence.Resolve are ported in reference_calibration_port_test.go. Move them into production with the first calibrating stage."),
			Reuses: []GoOwner{existing("internal/tensorstats", "Quantile", "a linear-interpolated quantile; the reference's nearest-rank and k-th smallest rules are not it, and numpy's median, (a + b)/2, differs from it in the last place")},
			Comparisons: []Comparison{
				numerical(CalibrationExampleTolerance, SpecificationFixture),
				numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/threshold.jsonl", SHA256: "94604833da75a1dff5540311c1abe58ebf299476504cd0e0c8959b543ed1ef01"}),
			},
		},
		{
			Name: "publication", Kind: CrosswalkContract, Section: "§8", Reference: "combine_sharegpt/export/publish.py",
			Owner:       bound(datasetPackage, "PublishGeneration", publishGenerationSymbol, "publishes a generation: written to a stage, read back to its inventory, renamed to the directory its inventory's identity names (the reference's id is the SHA-256 of [path, SHA-256] pairs; the inventory's identity also binds each file's size, format and modality), reused when already on disk, then registered by moving the name's alias in the store's batch, the reference's manifest rename; lacks the cleanup of replaced generations (none is removed) and the export's manifest itself"),
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/export/manifest.json", SHA256: "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/manifest.json", SHA256: "f583d3a271d20e9d5d51e0dac3f68ac11a994127ed71a0d5b098d4eb67ae74bb"})},
		},

		// Registered stages, in the reference's run order.
		{
			Name: "ingest", Kind: CrosswalkMapStage, Section: "§8", Reference: "combine_sharegpt.ingest.ingest.Ingest",
			Owner: bound(datasetPackage, "ReferenceSource.Read", referenceReadSymbol, "reads one bounded record (ReadRawRecords) through its convention, the inline marker set, the turn grammar and media identification to the reference's turns, extras, tools, media and record id or quarantine reason, and the common-format importer (ImportCommonFormat) reads through it; lacks the stage around it: occurrences ranked by priority and the dump's rows (ported beside the test in reference_ingest_port_test.go), the Parquet row as the canonical JSON of every column, auto selection of a convention by the file's profile, the unit input hash and the run report"),
			Reuses: []GoOwner{
				bound(datasetPackage, "OpenParquetRows", openParquetRowsSymbol, "the bounded Parquet row reader, for images.parquet"),
				existing("internal/objectstore", "Store", "content-addressed media bytes"),
			},
			Comparisons: []Comparison{
				entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/000-ingest.jsonl.gz", SHA256: "80379a7f2af7c7230a782738edc4f1646fb14b252f9dfd4822b2f0b3a6dfad1d"}),
				exact(FixtureRef{Path: "fixtures/golden/m1/dump/source.jsonl", SHA256: "f7156f43aca3ecb972d4b11feac899d3c8c4bafe4f1b94361be35f4960f586f5"}, FixtureRef{Path: "fixtures/golden/m1/dump/occurrence.jsonl", SHA256: "02d3b96aef94966bb2c07bee0de792710450e1b79d2b44a9da7c9d766ae56fb7"}, FixtureRef{Path: "fixtures/golden/m1/dump/conversation.jsonl", SHA256: "9b729abc477a9278261c06ba0517f9b8ae754a04907342f504014f1dbc00dd27"}, FixtureRef{Path: "fixtures/golden/m1/dump/message.jsonl", SHA256: "93628deedb7b1e97cdf88574e0da5e34ecf81c8c26a21923f12f84a5fa590ae4"}, FixtureRef{Path: "fixtures/golden/m1/dump/quarantine.jsonl", SHA256: "bf324221156537c3fea0c20be33d0b84007512f6eef694147cd13c1aec131ce6"}, FixtureRef{Path: "fixtures/golden/m1/dump/record_extra.jsonl", SHA256: "62c6b7698b28187c3426defd93a0fe055766f471947d0418343d76cf3ef86061"}, FixtureRef{Path: "fixtures/golden/m1/dump/occurrence_tool.jsonl", SHA256: "9b693aa31b28000068e247d514c37ed889ea5d8a9f802c8d268bfef8118942a0"}, FixtureRef{Path: "fixtures/golden/m1/dump/media.jsonl", SHA256: "e953966c58706b823533cdc41ced133c63e9e56a51074ff86978aad9ebebf37d"}, FixtureRef{Path: "fixtures/golden/m1/dump/media_location.jsonl", SHA256: "c338aee07e8dc4595fc06dab3c54e7e22e0ac32ccb6cbfd20c569a75db6c934a"}),
			},
		},
		{
			Name: "analyze", Kind: CrosswalkMapStage, Section: "§10", Reference: "combine_sharegpt.analysis.stage.Analyze",
			Owner:       toMake(datasetPackage, "segments (fence, code, tag, json, math, prose) and sentences per distinct text hash; its prose tokens are ported beside the exact-overlap test (eval-overlap)"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/001-analyze.jsonl.gz", SHA256: "bed45c592009b3d6e9037e20f1bb2280fd4d596eee7a81af871bf1f25b1a094c"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/text_analysis.jsonl", SHA256: "f8795844b9533b841fac48a9171d25140f13055118df6855f2f11e356f5bd34c"})},
			Unpinned:    "fixtures/spec/segment_vectors.json, sentence_vectors.json and token_vectors.json lie outside the pin's golden inventory",
		},
		{
			Name: "clean", Kind: CrosswalkMapStage, Section: "§11", Reference: "combine_sharegpt.clean.stage.Clean",
			Owner:       toMake(datasetPackage, "the rule registry applied to a fixed point, would-empty and reject flags and clean events, over segments and sentences, ported beside its test (reference_clean_port_test.go) until a command cleans a dataset; lacks the script statistics (turn_script: NFKC and each letter's Unicode name)"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/002-clean.jsonl.gz", SHA256: "4dff7bc12544852e09a79cd638570935a208ed10c96c88df0f86353be9c64564"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/clean_message.jsonl", SHA256: "239e95ac1d3ae3bbcf4f6a0fe8ac839ef8c29d4cc4a44757608f5fce8cb2e051"}, FixtureRef{Path: "fixtures/golden/m1/dump/clean_event.jsonl", SHA256: "656aa170fc8639a3c13b1e78c38ad28b5ebb75ffbf66c53b259b58a933195bda"}, FixtureRef{Path: "fixtures/golden/m1/dump/turn_script.jsonl", SHA256: "e5d54caa2cd80b04102f45b8c6c660e47eae7eba729320e859090c994b1270a6"})},
		},
		{
			Name: "dedup-exact", Kind: CrosswalkReduceStage, Section: "§8", Reference: "combine_sharegpt.dedup.exact.DedupExact",
			Owner:       toMake(datasetPackage, "dup_of and prefix_of by clean hash, eval members kept, contains-eval flags, and the eligible training view of the exact facts, ported beside TestExactOverlapKeepsHigherPriorityEvalCopiesOutOfTraining (reference_overlap_port_test.go) until the stage runner calls it; prefix hashes are ConversationHash over each prefix of the cleaned turns; lacks the run report's exclusions and notes"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/003-dedup-exact.jsonl.gz", SHA256: "1deca6547017b38962a2b9d82a9ba02d49cc263b2007e6c5f3d078c17c407408"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/conversation.jsonl", SHA256: "9b729abc477a9278261c06ba0517f9b8ae754a04907342f504014f1dbc00dd27"})},
		},
		{
			Name: "embed-text", Kind: CrosswalkMapStage, Section: "§15", Reference: "combine_sharegpt.embed.stage.EmbedText",
			Owner:       toMake(curationPackage, "vector identity, templates, chunked long turns, the append-only float32 vector file and its row index, through recorded embedding calls"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/004-embed-text.jsonl.gz", SHA256: "7dae4f5af534296400ebaef07cd4a145c6259d1fb948b3b5aa5e3082984cd721"}), exact(FixtureRef{Path: "fixtures/golden/stages/vectors/caches.jsonl.gz", SHA256: "bceb90ffc51b6cafb9d1d520751876837f66b1e457e1f7da7e3f1634be04e08d"}, FixtureRef{Path: "fixtures/golden/stages/vectors/files/text-d64eb8821e5d2f14.f32", SHA256: "872fa7baccc0888938c9a5d7fb0082e729c97cbe09a08ed505d8873254c6b43b"})},
		},
		{
			Name: "term-df", Kind: CrosswalkMapStage, Section: "§16", Reference: "combine_sharegpt.lexical.df.TermDf",
			Owner:       toMake(datasetPackage, "document lengths, postings and document frequencies maintained by addition and retraction"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/005-term-df.jsonl.gz", SHA256: "0b9a6d196a55f82760517aacbb25315bc82ba667c58d3bd952c8c6be92d8ac1e"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/term_df.jsonl", SHA256: "0f452a9025bfa3b34caf778de0d7373ae4dc52bb9d051463c1d19ed697d2bd90"}, FixtureRef{Path: "fixtures/golden/m1/dump/posting.jsonl", SHA256: "1a9874af0a7c5b7e7d709592acaced4dd92c7dedfcfdf53d3947b3662fa96401"}, FixtureRef{Path: "fixtures/golden/m1/dump/lexical_doc.jsonl", SHA256: "c858f6adad48d6347584f54981cac0a316583289195d8ad3a40aeb1a61725adf"})},
		},
		{
			Name: "near-candidates", Kind: CrosswalkReduceStage, Section: "§17", Reference: "combine_sharegpt.dedup.candidates.NearCandidates",
			Owner:       toMake(datasetPackage, "combined and question-vector neighbours and BM25 ratio neighbours, measures to 6 places. Replayed by TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 in reference_near_test.go."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/006-near-candidates.jsonl.gz", SHA256: "3cc29e2080afff3fd1d4be84af8f698c4dda7b891d2b0144197b29308c67b369"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/near_candidate.jsonl", SHA256: "90dc29521f6503bcf3cb3b2e524cd676b7e5608cc16be22840feb65d97133b9c"}, FixtureRef{Path: "fixtures/golden/m2/dump/near_searched.jsonl", SHA256: "39617b9667009891b25d1d9505df4d20d6099edea852fb9953bcea94b1428736"})},
		},
		{
			Name: "near-calibrate", Kind: CrosswalkReduceStage, Section: "§17", Reference: "combine_sharegpt.dedup.calibrate.NearCalibrate",
			Owner:       toMake(datasetPackage, "null, constructed and judged real pairs feeding the §14 threshold rule with the expected-chance condition. Replayed by TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 in reference_near_test.go."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/007-near-calibrate.jsonl.gz", SHA256: "fee5c5edb0decedfad4b66b56f7e0ec7b554dc190dc33380e521bbfc827bae0d"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/threshold.jsonl", SHA256: "94604833da75a1dff5540311c1abe58ebf299476504cd0e0c8959b543ed1ef01"})},
		},
		{
			Name: "near-verify", Kind: CrosswalkReduceStage, Section: "§17", Reference: "combine_sharegpt.dedup.verify.NearVerify",
			Owner:       toMake(datasetPackage, "the six checks in order, s_q and s_a on 6-place values. Replayed by TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 in reference_near_test.go."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/008-near-verify.jsonl.gz", SHA256: "e12dab9b5110258227f6492268143ee40c0bcf3f5d10472d4b5700c212b52af7"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/near_verdict.jsonl", SHA256: "aea66ce2a8b88f70565e9cc2dec4a0542dfac277e7350807b28ce6db05e67109"})},
		},
		{
			Name: "related-groups", Kind: CrosswalkReduceStage, Section: "§17", Reference: "combine_sharegpt.dedup.related.RelatedGroups",
			Owner:       toMake(datasetPackage, "the null tail model threshold, leader groups, split families and withheld bridges. Replayed by TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 in reference_near_test.go."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/009-related-groups.jsonl.gz", SHA256: "6de902ae1034a6bf646484ca21139597b258c3e0a1830c277fa34e549b044fdc"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/related_group.jsonl", SHA256: "060a739ba0a864380c46e7ef7b0f24b6f78d0b39b38b525ab2b2c8ac56800147"}, FixtureRef{Path: "fixtures/golden/m2/dump/related_link.jsonl", SHA256: "ac23a68bfa02633a56eef3858abda6ab3b6e45246d3f5941e79973b28f973ba5"})},
		},
		{
			Name: "areas", Kind: CrosswalkReduceStage, Section: "§19", Reference: "combine_sharegpt.evalsets.areas.Areas",
			Owner:       toMake(curationPackage, "declared areas, or the rank graph with local outlier factor and deterministic Leiden communities. TestReleasedAreasMatchPinnedFamilies replays the graph on both pinned releases and isolates the fit view."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/010-areas.jsonl.gz", SHA256: "090b85e4df8e0e6e98694a06a6bde042fc53f243d5466b34478bc5bf7577a5dc"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/area.jsonl", SHA256: "8c5952ebc9714348ba14414fa12b7f7166dfe35ce11e70806d657f9d1a47c353"})},
		},
		{
			Name: "byte-files", Kind: CrosswalkMapStage, Section: "§8", Reference: "combine_sharegpt.media.chunks.ByteFiles",
			Owner:       toMake(datasetPackage, "files reassembled from hex chunks by signature, completeness and the byte layout that writes the source again, ported beside its test (reference_ingest_port_test.go readByteChunks, writeByteChunks) until a command reads a byte-chunks source; lacks storing the files in the object store"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/011-byte-files.jsonl.gz", SHA256: "e4d0d0d70b04e963bc2d69d2930eb6707984de719c3008b2f2be50f9d0dbc155"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/byte_file.jsonl", SHA256: "3706962fe0eade05cc4c9dee5d027f1b1eaff6224f1e1fa1f509e0169dc33eae"}, FixtureRef{Path: "fixtures/golden/m1/dump/byte_source.jsonl", SHA256: "35bf348323dae2fc055877cd5c4fea890b8e95628ec9d37993e5607e0fc06b50"})},
		},
		{
			Name: "embed-media", Kind: CrosswalkMapStage, Section: "§15", Reference: "combine_sharegpt.media.embed.EmbedMedia",
			Owner:       toMake(curationPackage, "image and audio blobs of kept conversations embedded through recorded chat calls into per-kind vector files; its rows are caches the dump leaves out, so it has no stage entry"),
			Reuses:      []GoOwner{existing("internal/objectstore", "Store", "the media bytes, read verified against their digest")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/stages/vectors/caches.jsonl.gz", SHA256: "bceb90ffc51b6cafb9d1d520751876837f66b1e457e1f7da7e3f1634be04e08d"}, FixtureRef{Path: "fixtures/golden/stages/vectors/files/image-4aab8b99e4ac5503.f32", SHA256: "f71a414feb9d84009eca06b26a01acb6c0a7deca76e030199f41a66d1f4e0884"}, FixtureRef{Path: "fixtures/golden/stages/vectors/files/audio-96c2683afb2f28d4.f32", SHA256: "5c5510cd2b84aae6cc63abe65c41c7096343c785d9c2fea5c4e60923f655db9e"})},
		},
		{
			Name: "caption-alignment", Kind: CrosswalkReduceStage, Section: "§15", Reference: "combine_sharegpt.media.alignment.CaptionAlignment",
			Owner:       toMake(curationPackage, "image-caption scores in one space, the derangement threshold and caption-misaligned flags"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/012-caption-alignment.jsonl.gz", SHA256: "cf95b0f06b6e1134d762efedfb5b39e8e47d08707fe092ff134479c32ee0b8f9"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/caption_alignment.jsonl", SHA256: "b8ee2e96cbdafa6f7b09bea534b594a06842ff42b7bb0812ebec3229961c94c4"})},
		},
		{
			Name: "near-cluster", Kind: CrosswalkReduceStage, Section: "§17", Reference: "combine_sharegpt.dedup.cluster.NearCluster",
			Owner:       toMake(datasetPackage, "leader clustering in canonical order and the same-question and same-answer flags. Replayed by TestNearDuplicateFamiliesAndWithheldBridgesMatchM2 in reference_near_test.go."),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/013-near-cluster.jsonl.gz", SHA256: "6fe547da136134e527d1034a6eafc0779208e0905739bd1c431fa92acfe8c51c"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/near_cluster.jsonl", SHA256: "1047c54e8ce6911bc627bb987cdcd7f9f32fa8f2d366ff2b99ebf1370f1f233e"}, FixtureRef{Path: "fixtures/golden/m2/dump/near_clustered.jsonl", SHA256: "39617b9667009891b25d1d9505df4d20d6099edea852fb9953bcea94b1428736"})},
		},
		{
			Name: "ngram-counts", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.ngrams.NgramCounts",
			Owner:       toMake(curationPackage, "per-cluster n-gram and template counts with collapse"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/014-ngram-counts.jsonl.gz", SHA256: "7464a3c3cf33847b612a276e3a25c76e4d65aba6d120ec7a8f5cc5fe5dac6701"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_candidate.jsonl", SHA256: "211f13406fb74ca5777e00d02c8827595a83a0a55d109f5f8eda8d9c9fc014d5"})},
		},
		{
			Name: "phrase-z", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.reference.PhraseZ",
			Owner:       toMake(curationPackage, "reference counts and the prior-smoothed log-odds delta and z"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/015-phrase-z.jsonl.gz", SHA256: "3061b9c99dcb0c432b9a01192b7c35331060d1089b3a6736bd1dfb5ca4878536"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_stat.jsonl", SHA256: "f331b20d0e2545badb734f12bdc5c261a37b1891faad980476001ab04ee2a527"}), numerical(PhraseExampleTolerance, SpecificationFixture)},
		},
		{
			Name: "phrase-null", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.null.PhraseNull",
			Owner:       toMake(curationPackage, "the hash-ordered permutation null of the largest z and its threshold"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/016-phrase-null.jsonl.gz", SHA256: "85762d14a62ab77268f780bd630c888c2443252ba1fd066b30b0ff9f54e4d782"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/meta.jsonl", SHA256: "3bf48705726ed6c019cce7f396e5c719ff7074973512a9ed1cd6b34ebaacb417"})},
		},
		{
			Name: "phrase-topics", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.topics.PhraseTopics",
			Owner:       toMake(curationPackage, "neighbour enrichment of a phrase's clusters against a hash-resampled null"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/017-phrase-topics.jsonl.gz", SHA256: "522108c664d1594ee3c78845f3d9500bb574ef5fe261b71d42becbaf660c2eda"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_topic.jsonl", SHA256: "5ca62073972aa2dc637a98ec716cbb390e1174403e783cdb351c776a1ec63809"})},
		},
		{
			Name: "phrase-accept", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.accept.PhraseAccept",
			Owner: toMake(curationPackage, "the acceptance order (overrides, z, topic bound, sources), reward and held-out sets, the table version; it runs twice in the golden run, the second after the rewriter audit"),
			Comparisons: []Comparison{
				entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/018-phrase-accept.jsonl.gz", SHA256: "7f54350f8c5e67503ff2a77371ec0bdfba2e200a947d19e69eb68f24afee9a74"}, FixtureRef{Path: "fixtures/golden/stages/entries/032-phrase-accept.jsonl.gz", SHA256: "c0b3bb7f1a08f0ffa301b6f524b6747800d086a37957f991c15c0e9cd5b1c84c"}),
				numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_table.jsonl", SHA256: "036ab25f4d55fa07d491251ad7c2626e602adcaddef176337963ac69974f17b3"}),
				exact(FixtureRef{Path: "fixtures/golden/m3/planted.json", SHA256: "a364ee0f9971c32a5b1ba97d544564067996729303d3bf5ac5a3f6a1e9120054"}, FixtureRef{Path: "fixtures/golden/m4/dump/phrase_table.jsonl", SHA256: "311061a7bf28bda67e5417873024b7c04babe1dd2d9da429d6d0c000e6d0acd7"}),
			},
		},
		{
			Name: "phrase-hits", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.score.PhraseHits",
			Owner:       toMake(curationPackage, "every accepted phrase's occurrences per assistant turn and the densities, rescored on change"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/019-phrase-hits.jsonl.gz", SHA256: "02fa5552e3cf52b0f221d2d54553f58264e0927cfcbc99a131b8120861fb8237"}), numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_hit.jsonl", SHA256: "b5a2ac9dcec39f6dbfe7c4d1f95c94f132fb1eb6f94ed2cc2c0060a74875c3d9"}, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_density.jsonl", SHA256: "e6deee7892231ae6be8c661863fdec81a4e3af81b4393fefd12e88e3a348c387"})},
		},
		{
			Name: "deslop-validity", Kind: CrosswalkReduceStage, Section: "§21", Reference: "combine_sharegpt.rewrite.validity.DeslopValidity",
			Owner:       toMake(curationPackage, "the meaning threshold and fluency margin calibrated on judged constructed and real pairs"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/020-deslop-validity.jsonl.gz", SHA256: "38b376782401ba281cd364b3ef35ea81d2174ce1249dbd6b7abe60b843d8a622"}), exact(FixtureRef{Path: "fixtures/golden/m4/dump/threshold.jsonl", SHA256: "ac5e1a585dd6366cdc348fdc2c69a4b1bd74cbbbbbc756835178aa95b7662b66"})},
		},
		{
			Name: "deslop-rewrite", Kind: CrosswalkMapStage, Section: "§21", Reference: "combine_sharegpt.rewrite.deslop.DeslopRewrite",
			Owner:       toMake(curationPackage, "rewrite units and their recorded attempts with the phrase, invariant, length, meaning and fluency checks"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/021-deslop-rewrite.jsonl.gz", SHA256: "71c2b8c57483d4dcf70a629d172df011abd8646f12d4267aaa12e35a1779b7ff"}), exact(FixtureRef{Path: "fixtures/golden/m4/dump/rewrite_attempt.jsonl", SHA256: "f54d8e8bfee56b65d2cb5dd64ec2e41db8dcb7d4dfd7d3ce93fb563a7afc2c1f"}, FixtureRef{Path: "fixtures/golden/m4/dump/rewrite_unit.jsonl", SHA256: "9cf6478ea2a57e0e91ed749adcf99172c447180311bafbf8b00bb220f612fa59"})},
		},
		{
			Name: "deslop-assemble", Kind: CrosswalkReduceStage, Section: "§21", Reference: "combine_sharegpt.rewrite.assemble.DeslopAssemble",
			Owner:       toMake(curationPackage, "accepted rewrites spliced into cleaned turns, edits with offsets, exhausted and fully-rewritten flags"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/022-deslop-assemble.jsonl.gz", SHA256: "9846451d8700d8ce0498248d1853c765decdf22b7152eedfc2610f3e463bd4d5"}), exact(FixtureRef{Path: "fixtures/golden/m4/dump/deslop_message.jsonl", SHA256: "d961a30cd414070dd58a4c798eb304a2941108d43b5716b2d063d3be3586bae4"}, FixtureRef{Path: "fixtures/golden/m4/dump/deslop_edit.jsonl", SHA256: "09b92ec2324eb995babec4bdb8d660b514803f22aed703ae9ff8b935f8dd9288"}, FixtureRef{Path: "fixtures/golden/m4/dump/conversation_flag.jsonl", SHA256: "185ddbcf2ac87fa86634a92dfd447f4cc4a750df937d45875af3d5156d4fbf10"})},
		},
		{
			Name: "deslop-audit", Kind: CrosswalkReduceStage, Section: "§21", Reference: "combine_sharegpt.slop.audit.DeslopAudit",
			Owner:       toMake(curationPackage, "the rewriter's inserted n-grams over the null threshold as candidates, by round"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/023-deslop-audit.jsonl.gz", SHA256: "39208a717576a3d83433f511f58fde87d8f0cf476fc09dbb1a3e1f51f1fb7cf8"}), exact(FixtureRef{Path: "fixtures/golden/m4/dump/rewriter_candidate.jsonl", SHA256: "c31a790ebee71d71e3c9d4f34ee54dbd1b59cbc76fac1725198396144b3ed6a1"}, FixtureRef{Path: "fixtures/golden/m4/dump/meta.jsonl", SHA256: "cceef115a7a31ea768ecce043b083a588c988808a92985431710937a7c8e27c4"})},
		},
		{
			Name: "eval-overlap", Kind: CrosswalkReduceStage, Section: "§12", Reference: "combine_sharegpt.eval.overlap.EvalOverlap",
			Owner: toMake(datasetPackage, "13-token runs over eval texts and reference lines, overlaps-eval flags and short-prompt matches, with the prose tokens of §10, ported beside TestExactOverlapKeepsHigherPriorityEvalCopiesOutOfTraining (reference_overlap_port_test.go) until the stage runner calls it; lacks NFKC and the run report's exclusions and notes"),
			Comparisons: []Comparison{
				entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/024-eval-overlap.jsonl.gz", SHA256: "5b1139c1c7e921f79b2f1549d3e61dc3b0db5c6c88061bb255d6b47cdbcb6673"}),
				exact(FixtureRef{Path: "fixtures/golden/m1/dump/conversation_flag.jsonl", SHA256: "ab3e740c72029cfde85c6171a42efcff24c3c72d4cc40403fc6db75a7d0631c8"}),
				reviewed("prose tokens normalize with NFC where the reference takes NFKC (Overgo holds no compatibility decomposition) and lowercase by Go's simple mapping with Python's capital I with dot above but without its final sigma; no golden m1 text tokenizes differently", FixtureRef{Path: "fixtures/golden/stages/corpus/eval_reference.txt", SHA256: "1146f6334fd98e345784cb7f37e5e276deedb19f371b23c59c44b87caefe80ec"}),
				reviewed("a run is keyed by its tokens joined by U+001F, not BLAKE2b-96 of them: exact where the reference's key could collide, and the key is never written", FixtureRef{Path: "fixtures/golden/m1/dump/conversation_flag.jsonl", SHA256: "ab3e740c72029cfde85c6171a42efcff24c3c72d4cc40403fc6db75a7d0631c8"}),
			},
		},
		{
			Name: "system-leakage", Kind: CrosswalkReduceStage, Section: "§22", Reference: "combine_sharegpt.rewrite.leakage.SystemLeakage",
			Owner:       toMake(curationPackage, "the leakage bound calibrated on judged style-only and copied prompts"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/025-system-leakage.jsonl.gz", SHA256: "98d95e147eb7410345a23e5a9473d4288138f34d3e8f584c5438566480972919"}), exact(FixtureRef{Path: "fixtures/golden/m5/dump/threshold.jsonl", SHA256: "d83e43b64b08301366a953f3cf8554ec4239d315908a73b99dff58b07501a96c"})},
		},
		{
			Name: "system-prompt", Kind: CrosswalkMapStage, Section: "§22", Reference: "combine_sharegpt.rewrite.system_prompt.SystemPrompt",
			Owner:       toMake(curationPackage, "exchange selection, recorded rewrite attempts and their checks, improved prompts beside the original"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/026-system-prompt.jsonl.gz", SHA256: "523af82c2cee447fb40b3c3cc3f5dacfa94ba5073820bbfa2fc1fe67943d3621"}), exact(FixtureRef{Path: "fixtures/golden/m5/dump/system_prompt.jsonl", SHA256: "3773be5fb6876782452110497c49472af80d345cdab22b4b55b49164fe0c4602"}, FixtureRef{Path: "fixtures/golden/m5/dump/system_attempt.jsonl", SHA256: "654bd60dca5a55be09a24f55570422639b97a97b4a082c6cb983041e3d0952d2"}, FixtureRef{Path: "fixtures/golden/m5/dump/conversation_flag.jsonl", SHA256: "8bca9a24b1ab0b40e2b79c949d9402b0c1f227f4832ad5aa541f77d0af5f4671"}, FixtureRef{Path: "fixtures/golden/m5/dump/meta.jsonl", SHA256: "a5f5e2c5b3a622cc81d657fd201fd2ee6b9939ac84ac18116126e55845eede90"})},
		},
		{
			Name: "token-counts", Kind: CrosswalkMapStage, Section: "§13", Reference: "combine_sharegpt.model.tokens.TokenCounts",
			Owner:       toMake(curationPackage, "one recorded /tokenize call per distinct renderable text and model; Overgo's local tokenizers are not the tokenizer role and are not used for it"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/027-token-counts.jsonl.gz", SHA256: "f9d0c3289a616a356625a50643f8a2601f379ac450e5bf264b295381e2b00b9c"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/token_count.jsonl", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"})},
		},
		{
			Name: "tool-validate", Kind: CrosswalkMapStage, Section: "§8", Reference: "combine_sharegpt.ingest.tools.ToolValidate",
			Owner:       toMake(datasetPackage, "tool definition and call checks as flags, nothing changed, ported beside its test (reference_ingest_port_test.go validateReferenceTools) until a command validates a dataset's tools"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/028-tool-validate.jsonl.gz", SHA256: "5dff1cc1ac0a83d39a43c661c2dadc401a6a1f3271bfb1990dbba92cf45faba2"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/conversation_flag.jsonl", SHA256: "ab3e740c72029cfde85c6171a42efcff24c3c72d4cc40403fc6db75a7d0631c8"})},
		},
		{
			Name: "export-sft", Kind: CrosswalkReduceStage, Section: "§8", Reference: "combine_sharegpt.export.sft.ExportSft",
			Owner: toMake(datasetPackage, "selection, exclusions, variants, contexts, token limits, prompt selection and partitioned rendering by the openai_messages and sharegpt specs, published as one generation"),
			Reuses: []GoOwner{
				bound(datasetPackage, "ImportCommonFormat", importCommonFormatSymbol, "the importer whose messages contract the openai_messages export satisfies (SPEC §8): the export's reader"),
				bound(datasetPackage, "SplitOf", splitOfSymbol, "memberships of the partitions"),
				bound(datasetPackage, "PublicationBatch", publicationBatchSymbol, "the publication"),
			},
			Comparisons: []Comparison{
				exact(FixtureRef{Path: "fixtures/golden/m1/export/manifest.json", SHA256: "05139080e7fd4d2a6621a2e809399025bc8bcec6e9e77d26521c8f679eb54d96"}, FixtureRef{Path: "fixtures/golden/m1/export/openai_messages/train.jsonl", SHA256: "9cace5495d68d801573e9a0d680d5724887d0a375bb4f4a5bd19b459a28a245e"}, FixtureRef{Path: "fixtures/golden/m1/export/openai_messages/validation.jsonl", SHA256: "0e1eb6c4752e386a3bdd79bf20be7cfd9c452f9a3cb0e9b4381765f20b42432d"}, FixtureRef{Path: "fixtures/golden/m1/export/openai_messages/test.jsonl", SHA256: "866b2b91fa336447db69724f562fb8200aa41af0cbde85129e9906f813a3453d"}, FixtureRef{Path: "fixtures/golden/m1/export/openai_messages/eval/eval.jsonl", SHA256: "cc33d9d2caa899c1c54094ee39f217eeaf081d7caa7102fce21df0d71258da58"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/train.jsonl", SHA256: "2c133119362d06aef90e6b0a572c48d389a288a908f558ed634515df42d3dfa0"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/validation.jsonl", SHA256: "ce01b9717bcc0c8434aec47a538943ecd64d57df17233d5122c8725993d42cb6"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/test.jsonl", SHA256: "63364522458685766529e4b76df1e97750dca3928bffa8db31a09df679b73447"}, FixtureRef{Path: "fixtures/golden/m1/export/sharegpt/eval/eval.jsonl", SHA256: "086dfdcaa492c68a4d951753f457141aededc764e184d8220a073ffe63ecc7bc"}),
				numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/export/manifest.json", SHA256: "9590bfb02cbff53fa9e619d7f8b0ec593f8c7bfc0907d4a2a9d6b9d478c8a22a"}, FixtureRef{Path: "fixtures/golden/m2/export/openai_messages/train.jsonl", SHA256: "99485c9aa10092d6f2acd8b2fdab8017f8548d036f9632b502d7de7df47215c6"}, FixtureRef{Path: "fixtures/golden/m2/export/openai_messages/validation.jsonl", SHA256: "dfd50286b5b71c4a4ad460c1da2e47830087ea67edcd74e47bd6d61e9f5aeded"}, FixtureRef{Path: "fixtures/golden/m2/export/openai_messages/test.jsonl", SHA256: "78d2cc9df5df6c866aa003e22cdba2163e2078b7073a31508062016dc38a0368"}, FixtureRef{Path: "fixtures/golden/m2/export/openai_messages/eval/eval.jsonl", SHA256: "cc33d9d2caa899c1c54094ee39f217eeaf081d7caa7102fce21df0d71258da58"}, FixtureRef{Path: "fixtures/golden/m2/export/sharegpt/train.jsonl", SHA256: "83747495197e531159d42c678f4b2773ca525bfa049eb4af767c41fc69d3e54b"}, FixtureRef{Path: "fixtures/golden/m2/export/sharegpt/validation.jsonl", SHA256: "d3aa8f811bcfa6f14f3a2d63c7b336c064fc7d02f0ae0b4238f75daff6916c08"}, FixtureRef{Path: "fixtures/golden/m2/export/sharegpt/test.jsonl", SHA256: "e07982b3b7bcb74d29aa0da03ac41a7d29b370d59ec1e739d12806ce8bb1b532"}, FixtureRef{Path: "fixtures/golden/m2/export/sharegpt/eval/eval.jsonl", SHA256: "086dfdcaa492c68a4d951753f457141aededc764e184d8220a073ffe63ecc7bc"}),
				exact(FixtureRef{Path: "fixtures/golden/m6/export-sft/manifest.json", SHA256: "f583d3a271d20e9d5d51e0dac3f68ac11a994127ed71a0d5b098d4eb67ae74bb"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/openai_messages/train.jsonl", SHA256: "2dc358c211f5e94f57e127f47ddc7076ad01f1ca0df6bb918da8731f8608ed79"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/openai_messages/validation.jsonl", SHA256: "951c5719d6399c3dbc4b18e0a40b07d38393cd10a7b28119ca045fc87cb6b680"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/openai_messages/test.jsonl", SHA256: "769f2e0cc871d196510458d0ddd79f7d6fd3d8e5fbfee348d2adced630c33eea"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/openai_messages/eval/eval.jsonl", SHA256: "cc33d9d2caa899c1c54094ee39f217eeaf081d7caa7102fce21df0d71258da58"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/sharegpt/train.jsonl", SHA256: "0681dd8dbf13bf570c8802d27d32cfe1665732227f52db82c53940c5bb5d93d8"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/sharegpt/validation.jsonl", SHA256: "a84588bf6f9f53cf8f723e9fd79bfc6b410fb5c2a7dcc88a0b00397dd05dde2a"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/sharegpt/test.jsonl", SHA256: "34b0256adffa950dd39a73f39eb7e24394012fb004c0179f8341e9a3f91f69d7"}, FixtureRef{Path: "fixtures/golden/m6/export-sft/sharegpt/eval/eval.jsonl", SHA256: "086dfdcaa492c68a4d951753f457141aededc764e184d8220a073ffe63ecc7bc"}),
			},
		},
		{
			Name: "eval-set", Kind: CrosswalkReduceStage, Section: "§19", Reference: "combine_sharegpt.evalsets.select.EvalSet",
			Owner:       toMake(curationPackage, "the eval pool, allocation and published generation. TestReleasedSelectionsKeepOneItemPerFamily replays both designs on stage 010 and reserves each selected family immediately."),
			Comparisons: []Comparison{exact(SpecificationFixture)},
			Unpinned:    "no golden file holds an eval-set output or manifest at the pin; only the SPEC's allocation worked examples (item counts, half-widths at their printed places) are pinned, the stage 010 reducer recording covers selection and intervals but not publication",
		},
		{
			Name: "export-pairs", Kind: CrosswalkReduceStage, Section: "§8", Reference: "combine_sharegpt.export.pairs.ExportPairs",
			Owner:       toMake(curationPackage, "preference pair candidates, their exclusions, choice and partition, the rendered template file"),
			Reuses:      []GoOwner{existing("internal/trainingdata", "CompilePreferenceBatch", "the pair reader training uses")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m6/export-pairs/manifest.json", SHA256: "15cdf4b9f91d05f0b510d7437a1b36c2b777816ce459ab4322a05000c2215a1c"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/train.jsonl", SHA256: "9b45d6533193cb5badece32401cc01e337ec220c4937bb499250e2920be93764"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/validation.jsonl", SHA256: "a363397f0f79318377e517c9ec85c95d1fa83f28d5b52e82fedac6bffcd758db"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/test.jsonl", SHA256: "eaf27d5dad8b65f56a3ef753b7073d22c348620137e823ee0ba58233497c3e67"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/train.rendered.jsonl", SHA256: "ba98dbe860cfcbe676525e4ae8d4279d04f04e4baa86b5b6e980a0f1b94d606b"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/validation.rendered.jsonl", SHA256: "664d78652b8740ee949667c687711b5240e7cdf179aef7080c7fb8ceea9851ee"}, FixtureRef{Path: "fixtures/golden/m6/export-pairs/pairs/test.rendered.jsonl", SHA256: "a878596709185efc49b8775142a975449ed70ea028b352ff5fc468c84a58c49a"})},
		},
		{
			Name: "export-rollouts", Kind: CrosswalkReduceStage, Section: "§8", Reference: "combine_sharegpt.export.feedback.ExportRollouts",
			Owner:       toMake(curationPackage, "rollout groups of a turn's cleaned, de-slopped and attempt completions with rewards and the evaluator identity"),
			Reuses:      []GoOwner{existing("internal/trainingdata", "NewRolloutGroup", "the rollout group reader training uses")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m6/export-rollouts/manifest.json", SHA256: "dde4abfa18cc1baf7ad088f068338907d1b81b89e56fa0276a8dcf912ba4132b"}, FixtureRef{Path: "fixtures/golden/m6/export-rollouts/rollouts/train.jsonl", SHA256: "1efe90ffc823e7d6b55fdb902667ec340c4753794324119cf4770dfffe5944a4"}, FixtureRef{Path: "fixtures/golden/m6/export-rollouts/rollouts/validation.jsonl", SHA256: "46b371d475a2b670bb21ea293e3b7b4b325f2be3680e3deec2ba5575b1f104cc"}, FixtureRef{Path: "fixtures/golden/m6/export-rollouts/rollouts/test.jsonl", SHA256: "dbc717d9d65aa05d23f401dd12b729fa559f19741e390bb586d7cb67dd8527a5"})},
		},
		{
			Name: "export-unpaired", Kind: CrosswalkReduceStage, Section: "§8", Reference: "combine_sharegpt.export.feedback.ExportUnpaired",
			Owner:       toMake(curationPackage, "labelled desirable and undesirable completions by density thresholds"),
			Reuses:      []GoOwner{existing("internal/trainingdata", "CompileUnpairedBatch", "the unpaired completion reader training uses")},
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m6/export-unpaired/manifest.json", SHA256: "12b1199acf69f9fa5132f2b2977d7b9f7e1a478392112a0489b34a629aab555a"}, FixtureRef{Path: "fixtures/golden/m6/export-unpaired/unpaired/train.jsonl", SHA256: "10f02f460819246142438a1763054c94d20c5b677d888448808a298eeaec24f9"}, FixtureRef{Path: "fixtures/golden/m6/export-unpaired/unpaired/validation.jsonl", SHA256: "2118f9f1fac491cafc6e4c64ee8fe12582c0d01ed6b647e6f40779368ecd30fe"}, FixtureRef{Path: "fixtures/golden/m6/export-unpaired/unpaired/test.jsonl", SHA256: "b0dc1f48f9812e76610cf589af813b0d2742067343ffe251f7cd640ea0549dcc"})},
		},
		{
			Name: "media-near", Kind: CrosswalkReduceStage, Section: "§15", Reference: "combine_sharegpt.media.near.MediaNear",
			Owner:       toMake(datasetPackage, "image vector candidates, version-1 DCT crop fingerprints and verified family links in reference_media_near_test.go"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/029-media-near.jsonl.gz", SHA256: "c07a5dbe2e1a9e43555584ee14a1b122cc7101aa5c9baae85fa1371b4b1147ad"}), exact(FixtureRef{Path: "fixtures/golden/m1/dump/media_fingerprint.jsonl", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}, FixtureRef{Path: "fixtures/golden/m1/dump/media_near_pair.jsonl", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}, FixtureRef{Path: "fixtures/golden/m1/dump/media_cluster.jsonl", SHA256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"})},
		},
		{
			Name: "phrase-stability", Kind: CrosswalkReduceStage, Section: "§20", Reference: "combine_sharegpt.slop.stability.PhraseStability",
			Owner:       toMake(curationPackage, "the phrase table rebuilt on hash halves and the accepted-set overlap"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/030-phrase-stability.jsonl.gz", SHA256: "d8fff552cb6c8fd1eea7915d6021e687faf5d3ad3790393f6a82cc7f83f64bcf"})},
		},
		{
			Name: "retrieval-measure", Kind: CrosswalkReduceStage, Section: "§18", Reference: "combine_sharegpt.retrieval.measure.RetrievalMeasure",
			Owner:       toMake(curationPackage, "hit rates at 1, 5 and 10 of perturbed questions in meaning and words modes"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/031-retrieval-measure.jsonl.gz", SHA256: "1f202c601b04472f82c7f4d099aa584607cda47a6d348741639df795837e94f2"})},
		},

		// Entry points that are not stages.
		{
			Name: "deslop-rounds", Kind: CrosswalkEntryPoint, Section: "§21", Reference: "python -m combine_sharegpt deslop --rounds N",
			Owner:       stagesRule,
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m4/calls.json", SHA256: "9b66c2a35a05ef6717d964efb07a682267b743cd4658ba602abec3c35da02577"})},
		},
		{
			Name: "query", Kind: CrosswalkEntryPoint, Section: "§18", Reference: "python -m combine_sharegpt query (meaning, words, partition index)",
			Owner:       toMake(curationPackage, "meaning search through a recorded query embedding, BM25 words search, and the partition index of an export manifest"),
			Comparisons: []Comparison{entryRows(FixtureRef{Path: "fixtures/golden/stages/entries/031-retrieval-measure.jsonl.gz", SHA256: "1f202c601b04472f82c7f4d099aa584607cda47a6d348741639df795837e94f2"})},
		},
		{
			Name: "score", Kind: CrosswalkEntryPoint, Section: "§20", Reference: "python -m combine_sharegpt score; combine_sharegpt/slop/match.py score_text",
			Owner:       toMake(curationPackage, "the phrase matcher over token spans and runs"),
			Comparisons: []Comparison{numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_hit.jsonl", SHA256: "b5a2ac9dcec39f6dbfe7c4d1f95c94f132fb1eb6f94ed2cc2c0060a74875c3d9"}, FixtureRef{Path: "fixtures/golden/m3/dump/phrase_density.jsonl", SHA256: "e6deee7892231ae6be8c661863fdec81a4e3af81b4393fefd12e88e3a348c387"})},
			Unpinned:    "fixtures/spec/match_vectors.json lies outside the pin's golden inventory",
		},
		{
			Name: "check-clusters", Kind: CrosswalkEntryPoint, Section: "§17", Reference: "python -m combine_sharegpt check-clusters",
			Owner:       toMake(curationPackage, "the canonical rebuild of the stored clustering and its differences"),
			Comparisons: []Comparison{numerical(MilestoneTolerance, FixtureRef{Path: "fixtures/golden/m2/dump/near_cluster.jsonl", SHA256: "1047c54e8ce6911bc627bb987cdcd7f9f32fa8f2d366ff2b99ebf1370f1f233e"}, FixtureRef{Path: "fixtures/golden/m2/dump/near_verdict.jsonl", SHA256: "aea66ce2a8b88f70565e9cc2dec4a0542dfac277e7350807b28ce6db05e67109"})},
		},
		{
			Name: "export-chunks", Kind: CrosswalkEntryPoint, Section: "§8", Reference: "python -m combine_sharegpt export-chunks",
			Owner:       toMake(datasetPackage, "byte-chunks sources written again from their stored files and layout, byte for byte"),
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/stages/corpus/chunks.json", SHA256: "5145d740d7cf41391481cca110c6db9525c4322a42335edb1246989e2d45a057"}, FixtureRef{Path: "fixtures/golden/m1/dump/byte_source.jsonl", SHA256: "35bf348323dae2fc055877cd5c4fea890b8e95628ec9d37993e5607e0fc06b50"})},
		},
		{
			Name: "profile", Kind: CrosswalkEntryPoint, Section: "§8", Reference: "python -m combine_sharegpt profile",
			Owner:       toMake(datasetPackage, "the key-path profile that picks the one covering mapping spec of a source (auto)"),
			Comparisons: []Comparison{exact(FixtureRef{Path: "fixtures/golden/m1/dump/source.jsonl", SHA256: "f7156f43aca3ecb972d4b11feac899d3c8c4bafe4f1b94361be35f4960f586f5"})},
		},
		{
			Name: "audit", Kind: CrosswalkEntryPoint, Section: "§19", Reference: "python -m combine_sharegpt audit SUITE",
			Owner:       toMake("internal/evaluation", "per-area items, half-widths and weights, near-copies and train overlap. TestReleasedSelectionsKeepOneItemPerFamily replays the four-task audit separately from BBH."),
			Comparisons: []Comparison{exact(SpecificationFixture)},
			Unpinned:    "the SPEC's measured audit (bbh_sharegpt.json) names a suite file no pinned fixture holds; only its printed half-widths and weights are pinned",
		},
		{
			Name: "select-embedder", Kind: CrosswalkEntryPoint, Section: "§15", Reference: "python -m combine_sharegpt select-embedder",
			Owner: toMake(curationPackage, "candidate measures (related recall, hit rates, purity) with Wilson intervals and the choice rule"),
			Comparisons: []Comparison{
				reviewed("the choice falls to the fewest bytes per vector and then the most embeddings per second on the machine that runs it, so no fixture can pin it; the measures and intervals port with bind/stats", FixtureRef{Path: "fixtures/golden/stages/embed-text-stub_templates.yaml", SHA256: "a06d98702ab4beec7bb334dbd2153585e37da5725c0f4280a4135590bcff0624"}),
			},
		},
		{
			Name: "doctor", Kind: CrosswalkEntryPoint, Section: "§13", Reference: "python -m combine_sharegpt doctor",
			Owner: toMake(curationPackage, "the configured model roles' preflight"),
			Comparisons: []Comparison{
				reviewed("its SQLite (STRICT tables, 3.37, JSON functions) and free-space checks are of the reference's store, which Overgo does not use; the model-role checks port with bind/model-calls", FixtureRef{Path: "fixtures/golden/stages/config.yaml", SHA256: "02a46f4c8ebe00883d68e68e9ccdf965e1189d804513661e52931f10d983b8b0"}),
			},
		},
		{
			Name: "browse", Kind: CrosswalkEntryPoint, Section: "§18", Reference: "python -m combine_sharegpt browse",
			Owner: toMake("internal/server", "read-only browsing of the store and exports, if wanted"),
			Comparisons: []Comparison{
				reviewed("a local read-only web page over the database: no stage, no output and no golden file; its search view calls query, compared there", FixtureRef{Path: "fixtures/golden/stages/entries/031-retrieval-measure.jsonl.gz", SHA256: "1f202c601b04472f82c7f4d099aa584607cda47a6d348741639df795837e94f2"}),
			},
		},
	}
}

// The symbols internal/dataset binds by value, so a rename fails to compile.
var (
	jsonIDSymbol             = artifact.JSONID
	recordTextSymbol         = artifact.RecordText
	encodeRecordJSONSymbol   = artifact.EncodeRecordJSON
	conversationHashSymbol   = artifact.ConversationHash
	referenceReadSymbol      = ReferenceSource.Read
	splitOfSymbol            = SplitOf
	publicationBatchSymbol   = PublicationBatch
	publishGenerationSymbol  = PublishGeneration
	importCommonFormatSymbol = ImportCommonFormat
	openParquetRowsSymbol    = OpenParquetRows
)
