package evaluation

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/sequencescore"
)

// Derived-suite generation bounds, shared by every family: generation
// cases stop at the same output budgets lm_eval grants them, so scores
// compare across models on identical envelopes.
const (
	mathDerivedMaxTokens = 512
	// lm_eval 0.4.9.1, IFEval task v4.0: generation_kwargs.max_gen_toks.
	ifevalDerivedMaxTokens = 1280
)

// storeCase is one benchmark record joined with the catalog entry it
// came from: the entry name carries family/subset/split, the fields
// carry the case. undrawn marks a case left out of the part of its family
// a measurement run scores (drawShare): its family's assembler still reads
// it for what the family's cases share, the answers a task's cases choose
// among, and scores it only when the whole family is asked for.
type storeCase struct {
	entry      string
	subset     string
	ordinal    int
	fields     map[string]json.RawMessage
	parameters map[string]ifevalParameterBinding
	undrawn    bool
}

const (
	// suiteShare is the part of a large family a measurement run scores: one
	// case in ten. An evaluation is sized by the decision it serves, and the
	// decisions taken here on MMLU-Pro's 12,032 questions, BBH's 5,761 and
	// IFEval's 541 prompts need about a tenth of them (owner, 2026-10-10):
	// read whole, the three took about 16 hours of a measurement run. A tenth
	// reads within 0.014, 0.02 and 0.05 of the whole family's reading.
	suiteShare = 10
	// suiteDraw names the draw. A case's place in it is the digest of this
	// and the case's name, so the part drawn is the same on every machine and
	// moves only when this does.
	suiteDraw = "overgo/evaluation/suite-share/v1/"
	// wholeFamily is the ending of a family's name that asks for every case of
	// a family a measurement run scores a part of: "mmlu-pro/whole".
	wholeFamily = "/whole"
)

// suiteShares are the families a measurement run scores a part of, each
// with the field of its records that names a case's group, and none where
// the group is the catalog entry's subset. Every other family is scored
// whole.
var suiteShares = map[string]string{"mmlu-pro": "category", "bbh": "", "ifeval": ""}

// drawShare marks the cases of a family left out of the part a measurement
// run scores. Of each group it keeps the cases whose places in the draw come
// first, one in suiteShare of them rounded up, so every group keeps its
// share of the family and a group of few cases keeps one. field names the
// records' field a group is the value of; a record that names no group in it is an error.
func drawShare(cases []storeCase, field string) error {
	groups := map[string][]int{}
	for index, entry := range cases {
		group := entry.subset
		if field != "" {
			value, err := caseString(entry.fields, field)
			if err != nil {
				return fmt.Errorf("evaluation: %s case %d: %w", entry.entry, entry.ordinal, err)
			}
			group = value
		}
		groups[group] = append(groups[group], index)
	}
	place := func(index int) string {
		digest := sha256.Sum256(fmt.Appendf(nil, "%s%s/%d", suiteDraw, cases[index].entry, cases[index].ordinal))
		return string(digest[:])
	}
	for _, members := range groups {
		slices.SortFunc(members, func(left, right int) int { return strings.Compare(place(left), place(right)) })
		for _, index := range members[(len(members)+suiteShare-1)/suiteShare:] {
			cases[index].undrawn = true
		}
	}
	return nil
}

// spacedFamily reads a family's name ending in "/N" as the family and N, and
// another name as itself and none.
func spacedFamily(name string) (string, int, error) {
	family, count, cut := strings.Cut(name, "/")
	if !cut {
		return name, 0, nil
	}
	spaced, err := strconv.Atoi(count)
	if err != nil || spaced <= 0 {
		return "", 0, errors.Join(err, fmt.Errorf("evaluation: family %q ends in %q; a family's name ends in %s or in a count of its cases", name, count, wholeFamily))
	}
	return family, spaced, nil
}

// drawSpaced marks undrawn every case of a family but count of them taken
// evenly through it in its order.
//   - kept = case i*len/count for each i below count (mmlu-pro/40 keeps cases 0, 300 and 601 of 12,032 first)
//   - sized = the family's assembler reads the draw (suiteShares)
//   - refused for a family whose assembler would score every case anyway
//   - refused for more cases than the family holds
func drawSpaced(cases []storeCase, count int, sized bool) error {
	if !sized || count > len(cases) {
		return fmt.Errorf("a family scores %d of its %d cases taken evenly through it when it is one a measurement run scores a part of (%t) and holds that many", count, len(cases), sized)
	}
	for index := range cases {
		cases[index].undrawn = true
	}
	for taken := range count {
		cases[taken*len(cases)/count].undrawn = false
	}
	return nil
}

// DeriveStoreSuites compiles evaluation suites from the store's active
// benchmark catalog: every imported lm_eval dataset becomes cases of
// the suite kind its family was ported to, mirroring the conventions
// the port's own fixtures pin. No suite files exist anywhere -- the
// store is the configuration. Cases a family cannot express exactly
// (an IFEval instruction outside the rule vocabulary) are skipped and
// counted, never guessed at.
func DeriveStoreSuites(
	ctx context.Context,
	reader artifact.Reader,
	authorities ExactAuthorities,
) ([]CompiledSuite, map[string]int, error) {
	return deriveStoreSuites(ctx, reader, authorities, "")
}

// DeriveStoreSuiteFamily compiles one family's suite alone: the records
// of every other family are neither read nor compiled, so a worker asked
// for a hundred-case family does not spend minutes assembling the whole
// catalog first. An empty family derives every suite. A family a
// measurement run scores a part of (suiteShares) is compiled as that part,
// whole when its name ends in wholeFamily, as N of its cases taken evenly
// through the whole for "/N" (drawSpaced), or as independent development
// families outside the scored draw and demonstrations for "/development".
func DeriveStoreSuiteFamily(
	ctx context.Context,
	reader artifact.Reader,
	authorities ExactAuthorities,
	family string,
) ([]CompiledSuite, map[string]int, error) {
	return deriveStoreSuites(ctx, reader, authorities, family)
}

func deriveStoreSuites(
	ctx context.Context,
	reader artifact.Reader,
	authorities ExactAuthorities,
	wanted string,
) ([]CompiledSuite, map[string]int, error) {
	wanted, development := strings.CutSuffix(wanted, "/"+dataset.SliceViewDevelopment)
	if development {
		if _, ok := suiteShares[wanted]; !ok {
			return nil, nil, fmt.Errorf("evaluation: no development draw for %q", wanted)
		}
	}
	wanted, whole := strings.CutSuffix(wanted, wholeFamily)
	wanted, spaced, err := spacedFamily(wanted)
	if err != nil {
		return nil, nil, err
	}
	records, err := storeFamilies(ctx, reader, wanted)
	if err != nil {
		return nil, nil, err
	}
	families := records.families
	assemblers := map[string]func([]storeCase) (any, int, error){
		"mmlu": assembleMMLUSuite,
		// Read by likelihood on the plain text, MMLU-Pro is leaderboard_mmlu_pro's reading, its validation split's first
		// rows its demonstrations; asked through the chat template, it is asked alone.
		"mmlu-pro": func(cases []storeCase) (any, int, error) {
			if !development && authorities.Execution.Prompting == PromptingRawCompletion {
				return assembleMMLUProSuite(cases, records.shots["mmlu-pro"])
			}
			return assembleMMLUProSuite(cases, nil)
		},
		"bbh": func(cases []storeCase) (any, int, error) {
			if development || authorities.Execution.Prompting == PromptingRawCompletion {
				return assembleNativeBBH(cases, !development)
			}
			return assembleChoiceGroups("bbh", "lm-eval/leaderboard-bbh/v1.0", cases)
		},
		"musr":   assembleMuSRSuite,
		"dna":    assembleDNASuite,
		"math":   assembleMATHSuite,
		"ifeval": assembleIFEvalSuite,
	}
	names := slices.Sorted(maps.Keys(families))
	suites := make([]CompiledSuite, 0, len(names))
	skipped := map[string]int{}
	for _, name := range names {
		assemble := assemblers[name]
		field, sized := suiteShares[name]
		switch {
		case spaced > 0:
			if err := drawSpaced(families[name], spaced, sized); err != nil {
				return nil, nil, fmt.Errorf("evaluation: %s/%d: %w", name, spaced, err)
			}
		case sized && !whole:
			if err := drawShare(families[name], field); err != nil {
				return nil, nil, err
			}
		}
		units, err := suiteUnits(name, families[name], records.shots[name], development)
		if err != nil {
			return nil, nil, fmt.Errorf("evaluation: %s evidence: %w", name, err)
		}
		source, dropped, err := assemble(families[name])
		if err != nil {
			return nil, nil, fmt.Errorf("evaluation: assemble %s suite: %w", name, err)
		}
		if dropped > 0 {
			skipped[name] = dropped
		}
		data, err := json.Marshal(source)
		if err != nil {
			return nil, nil, err
		}
		compiled, err := CompileSuite(data, authorities)
		if err != nil {
			return nil, nil, fmt.Errorf("evaluation: compile derived %s suite: %w", name, err)
		}
		if err := compiled.bindUnits(source, units, development); err != nil {
			return nil, nil, err
		}
		suites = append(suites, compiled)
	}
	return suites, skipped, nil
}

// storeRecords are the records of the store's active benchmark catalog by the family each import was ported to: each
// family's cases, the rows of its demonstration split, which are no case of it, and the datasets its cases are records
// of.
type storeRecords struct {
	families, shots map[string][]storeCase
	datasets        map[string][]artifact.ID
}

// ErrNoBenchmarkCatalog is a store that holds no active benchmark catalog, so no suite is derived from it.
var ErrNoBenchmarkCatalog = errors.New("evaluation: active benchmark catalog is absent")

// storeFamilies reads the records of the store's active benchmark catalog, every family or the one wanted.
func storeFamilies(ctx context.Context, reader artifact.Reader, wanted string) (storeRecords, error) {
	id, bound, err := artifact.ResolveAlias(ctx, reader, benchmarkCatalogAlias)
	if err != nil {
		return storeRecords{}, fmt.Errorf("evaluation: the active benchmark catalog: %w", err)
	}
	if !bound {
		return storeRecords{}, ErrNoBenchmarkCatalog
	}
	catalog, found, err := benchmarkCatalogCodec().Read(ctx, reader, id)
	if err != nil || !found {
		return storeRecords{}, errors.Join(err, errors.New("evaluation: active benchmark catalog is unreadable"))
	}
	records := storeRecords{families: map[string][]storeCase{}, shots: map[string][]storeCase{}, datasets: map[string][]artifact.ID{}}
	for _, entry := range catalog.Entries {
		imported, found, err := dataset.ReadBenchmarkImport(ctx, reader, entry.Dataset)
		if err != nil || !found {
			return storeRecords{}, errors.Join(err, fmt.Errorf("evaluation: benchmark import %s is unreadable", entry.Name))
		}
		family, recognized := familyForConversion(imported.Spec.Conversion)
		if !recognized || wanted != "" && family.family != wanted {
			continue
		}
		// A family's demonstration split is no case of it, so no reading scores its rows, and no suite is bound to it.
		cases := records.families
		if family.shotSplit != "" && entry.Split == family.shotSplit {
			cases = records.shots
		}
		subset := entry.Name
		if parts := strings.Split(entry.Name, "/"); len(parts) >= 2 {
			subset = parts[1]
			if family.family == "musr" {
				subset = imported.Spec.Split
			}
		}
		var parameters map[artifact.ID]map[string]ifevalParameterBinding
		if entry.Parameters.Kind() != artifact.KindInvalid {
			parameters, err = readIFEvalParameters(ctx, reader, imported, entry.Parameters)
			if err != nil {
				return storeRecords{}, err
			}
		}
		first := len(cases[family.family])
		for ordinal, recordID := range imported.Records {
			record, found, err := dataset.ReadBenchmarkRecord(ctx, reader, recordID)
			if err != nil || !found {
				return storeRecords{}, errors.Join(err, fmt.Errorf("evaluation: benchmark record %d of %s is unreadable", ordinal, entry.Name))
			}
			fields := make(map[string]json.RawMessage, len(record.Fields))
			for _, field := range record.Fields {
				fields[field.Name] = field.Value
			}
			cases[family.family] = append(cases[family.family], storeCase{
				entry: entry.Name, subset: subset, ordinal: ordinal, fields: fields, parameters: parameters[recordID],
			})
		}
		if family.family == "mmlu-pro" {
			if err := restoreMMLUProKeys(imported.Spec, cases[family.family][first:]); err != nil {
				return storeRecords{}, err
			}
		}
		if family.shotSplit == "" || entry.Split != family.shotSplit {
			records.datasets[family.family] = append(records.datasets[family.family], entry.Dataset)
		}
	}
	if len(records.families) == 0 {
		if wanted != "" {
			return storeRecords{}, fmt.Errorf("evaluation: the catalog holds no %s family", wanted)
		}
		return storeRecords{}, errors.New("evaluation: the catalog holds no recognized benchmark families")
	}
	return records, nil
}

func caseString(fields map[string]json.RawMessage, name string) (string, error) {
	var value string
	if err := json.Unmarshal(fields[name], &value); err != nil {
		return "", fmt.Errorf("field %q: %w", name, err)
	}
	return value, nil
}

func caseInt(fields map[string]json.RawMessage, name string) (int, error) {
	var value int
	if err := json.Unmarshal(fields[name], &value); err != nil {
		return 0, fmt.Errorf("field %q: %w", name, err)
	}
	return value, nil
}

func caseStrings(fields map[string]json.RawMessage, name string) ([]string, error) {
	var value []string
	if err := json.Unmarshal(fields[name], &value); err != nil {
		return nil, fmt.Errorf("field %q: %w", name, err)
	}
	return value, nil
}

// choiceLetters yields A.. labels for one case's option count.
var choiceLetters = []string{"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}

// assembleMMLUSuite renders MMLU records in the lm_eval convention:
// the lettered options follow the question, the model continues with
// the answer letter, and log-likelihoods pick the choice.
func assembleMMLUSuite(cases []storeCase) (any, int, error) {
	suite := MultipleChoiceSuite{
		Kind: MultipleChoiceKind, Schema: "lm-eval/mmlu/v1.0", Source: "store/mmlu",
		Normalization: sequencescore.NormalizationSum, Aggregation: AggregationAccuracy,
	}
	for _, entry := range cases {
		question, err := caseString(entry.fields, "question")
		if err != nil {
			return nil, 0, err
		}
		choices, err := caseStrings(entry.fields, "choices")
		if err != nil {
			return nil, 0, err
		}
		answer, err := caseInt(entry.fields, "answer")
		if err != nil {
			return nil, 0, err
		}
		if len(choices) > len(choiceLetters) || answer < 0 || answer >= len(choices) {
			return nil, 0, fmt.Errorf("case %s/%d options are outside the letter vocabulary", entry.entry, entry.ordinal)
		}
		candidates := make([]string, len(choices))
		for index := range choices {
			candidates[index] = targetDelimiter + choiceLetters[index]
		}
		suite.Cases = append(suite.Cases, MultipleChoiceCase{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Prompt: letteredPrompt(question, choices),
			Candidates: candidates, Answer: answer,
		})
	}
	return suite, 0, nil
}

// letteredPrompt writes a question as lm-eval's MMLU tasks ask it.
//   - prompt = the question, each option after its letter, then the answer cue ("Q\nA. one\nB. two\nAnswer:")
func letteredPrompt(question string, options []string) string {
	prompt := strings.Builder{}
	prompt.WriteString(question)
	prompt.WriteByte('\n')
	for index, option := range options {
		fmt.Fprintf(&prompt, "%s. %s\n", choiceLetters[index], option)
	}
	prompt.WriteString("Answer:")
	return prompt.String()
}

// leaderboardShots is how many demonstrations lm-eval's leaderboard_mmlu_pro gives each question: its num_fewshot,
// the first rows of the validation split (its fewshot_split, sampler first_n).
const leaderboardShots = 5

// assembleMMLUProSuite asks MMLU-Pro as a grouped-choice suite grouped by category, each case after the first
// leaderboardShots rows of shots as its demonstrations, where shots are given.
//   - candidates = bare letters scored after targetDelimiter, as lm-eval's leaderboard_mmlu_pro writes its choices
//   - a demonstration = its question, options and cue, then its answer's letter after targetDelimiter, then a blank line,
//     as lm-eval writes a demonstration and joins it to the next (target_delimiter " ", fewshot_delimiter "\n\n")
func assembleMMLUProSuite(cases, shots []storeCase) (any, int, error) {
	suite := GroupedChoiceSuite{
		Kind: GroupedChoiceKind, Schema: mmluProSchema, Source: "store/mmlu-pro",
		Normalization: sequencescore.NormalizationSum, Delimiter: targetDelimiter,
	}
	if len(shots) > 0 && len(shots) < leaderboardShots {
		return nil, 0, fmt.Errorf("the demonstration split holds %d rows; a question is given %d", len(shots), leaderboardShots)
	}
	// The demonstrations are the suite's, shown before every case and written once.
	for _, shot := range shots[:min(len(shots), leaderboardShots)] {
		question, options, answer, _, err := mmluProRow(shot)
		if err != nil {
			return nil, 0, err
		}
		delimited := make([]string, len(options))
		for index := range options {
			delimited[index] = targetDelimiter + choiceLetters[index]
		}
		suite.Demonstrations = append(suite.Demonstrations, MultipleChoiceCase{
			Name: fmt.Sprintf("%s/%d", shot.entry, shot.ordinal), Prompt: letteredPrompt(question, options), Candidates: delimited, Answer: answer,
		})
	}
	for _, entry := range cases {
		if entry.undrawn {
			continue
		}
		question, options, answer, category, err := mmluProRow(entry)
		if err != nil {
			return nil, 0, err
		}
		suite.Cases = append(suite.Cases, DemonstratedChoice{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Group: category,
			Prompt: letteredPrompt(question, options), Candidates: slices.Clone(choiceLetters[:len(options)]), Answer: answer,
		})
	}
	return suite, 0, nil
}

// mmluProRow reads an MMLU-Pro record: its question, options, answer and category.
func mmluProRow(entry storeCase) (string, []string, int, string, error) {
	question, err := caseString(entry.fields, "question")
	if err != nil {
		return "", nil, 0, "", err
	}
	options, err := caseStrings(entry.fields, "options")
	if err != nil {
		return "", nil, 0, "", err
	}
	answer, err := caseInt(entry.fields, "answer_index")
	if err != nil {
		return "", nil, 0, "", err
	}
	category, err := caseString(entry.fields, "category")
	if err != nil {
		return "", nil, 0, "", err
	}
	if question == "" || slices.Contains(options, "") || len(options) > len(choiceLetters) || answer < 0 || answer >= len(options) {
		return "", nil, 0, "", fmt.Errorf("case %s/%d holds %d options and answer %d, or an empty question or option; a case asks a question among at most %d options, none empty, and answers one", entry.entry, entry.ordinal, len(options), answer, len(choiceLetters))
	}
	return question, options, answer, category, nil
}

// targetDelimiter separates a prompt that ends in its answer cue ("A:",
// "Answer:") from each scored candidate: lm-eval's target_delimiter, so a
// candidate is scored as the word the model would emit after the cue, not
// glued to the colon.
const targetDelimiter = " "

// assembleChoiceGroups retains the generated-answer protocol's observed option
// sets. Native raw likelihood uses assembleNativeBBH's declared options.
func assembleChoiceGroups(family, schema string, cases []storeCase) (any, int, error) {
	targetsByGroup := map[string][]string{}
	seen := map[string]map[string]int{}
	for _, entry := range cases {
		target, err := caseString(entry.fields, "target")
		if err != nil {
			return nil, 0, err
		}
		if seen[entry.subset] == nil {
			seen[entry.subset] = map[string]int{}
		}
		if _, exists := seen[entry.subset][target]; !exists {
			seen[entry.subset][target] = 0
			targetsByGroup[entry.subset] = append(targetsByGroup[entry.subset], target)
		}
	}
	candidatesByGroup := map[string][]string{}
	for group := range targetsByGroup {
		slices.Sort(targetsByGroup[group])
		candidatesByGroup[group] = make([]string, len(targetsByGroup[group]))
		for index, target := range targetsByGroup[group] {
			seen[group][target] = index
			candidatesByGroup[group][index] = targetDelimiter + target
		}
	}
	suite := GroupedChoiceSuite{
		Kind: GroupedChoiceKind, Schema: schema, Source: "store/" + family,
		Normalization: sequencescore.NormalizationMean,
	}
	for _, entry := range cases {
		if entry.undrawn {
			continue
		}
		input, err := caseString(entry.fields, "input")
		if err != nil {
			return nil, 0, err
		}
		target, err := caseString(entry.fields, "target")
		if err != nil {
			return nil, 0, err
		}
		suite.Cases = append(suite.Cases, DemonstratedChoice{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Group: entry.subset,
			Prompt:     "Q: " + input + "\nA:",
			Candidates: candidatesByGroup[entry.subset], Answer: seen[entry.subset][target],
		})
	}
	return suite, 0, nil
}

func assembleMuSRSuite(cases []storeCase) (any, int, error) {
	suite := GroupedChoiceSuite{
		Kind: GroupedChoiceKind, Schema: "lm-eval/leaderboard-musr/v1.0", Source: "store/musr",
		Normalization: sequencescore.NormalizationCharacters, TieBreak: TieBreakFirst,
	}
	for _, entry := range cases {
		narrative, err := caseString(entry.fields, "narrative")
		if err != nil {
			return nil, 0, err
		}
		question, err := caseString(entry.fields, "question")
		if err != nil {
			return nil, 0, err
		}
		encoded, err := caseString(entry.fields, "choices")
		if err != nil {
			return nil, 0, err
		}
		choices, err := parsePythonStringList(encoded)
		if err != nil {
			return nil, 0, fmt.Errorf("case %s/%d choices: %w", entry.entry, entry.ordinal, err)
		}
		answer, err := caseInt(entry.fields, "answer_index")
		if err != nil {
			return nil, 0, err
		}
		if answer < 0 || answer >= len(choices) {
			return nil, 0, fmt.Errorf("case %s/%d answer is outside its choices", entry.entry, entry.ordinal)
		}
		prompt := strings.Builder{}
		prompt.WriteString(narrative)
		prompt.WriteString("\n\n")
		prompt.WriteString(question)
		prompt.WriteString("\n\n")
		for index, choice := range choices {
			fmt.Fprintf(&prompt, "%d - %s\n", index+1, choice)
		}
		prompt.WriteString("Answer:")
		candidates := make([]string, len(choices))
		characters := make([]uint64, len(choices))
		for index, choice := range choices {
			candidates[index] = targetDelimiter + choice
			characters[index] = uint64(utf8.RuneCountInString(choice))
		}
		suite.Cases = append(suite.Cases, DemonstratedChoice{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Group: entry.subset,
			Prompt: prompt.String(), Candidates: candidates, CandidateCharacters: characters, Answer: answer,
		})
	}
	return suite, 0, nil
}

func assembleMATHSuite(cases []storeCase) (any, int, error) {
	suite := structuredGeneratedSuite{
		Kind: structuredGeneratedKind, Schema: "lm-eval/hendrycks-math/v1.0", Source: "store/math",
		Extractor: extractorDollarSpan, Equivalence: equivalenceLatexSurface,
	}
	dropped := 0
	for _, entry := range cases {
		problem, err := caseString(entry.fields, "problem")
		if err != nil {
			return nil, 0, err
		}
		solution, err := caseString(entry.fields, "solution")
		if err != nil {
			return nil, 0, err
		}
		answer, found := extractBoxed(solution)
		if !found {
			dropped++
			continue
		}
		suite.Cases = append(suite.Cases, structuredGeneratedCase{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Group: entry.subset,
			Prompt:    "Problem: " + problem + "\nAnswer:",
			MaxTokens: mathDerivedMaxTokens, Answers: []string{answer},
		})
	}
	if len(suite.Cases) == 0 {
		return nil, dropped, errors.New("no MATH solution carried a boxed answer")
	}
	return suite, dropped, nil
}

// extractBoxed returns the balanced content of the last \boxed{...}
// span -- the MATH corpus convention for the final answer.
func extractBoxed(solution string) (string, bool) {
	const marker = `\boxed{`
	start := strings.LastIndex(solution, marker)
	if start < 0 {
		return "", false
	}
	depth := 1
	for index := start + len(marker); index < len(solution); index++ {
		switch solution[index] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return solution[start+len(marker) : index], true
			}
		}
	}
	return "", false
}

// ifevalRuleFor maps one lm_eval instruction id and its kwargs onto
// the port's rule vocabulary. An instruction outside the vocabulary, or
// whose operands do not resolve, is refused as unmapped (errIFEvalUnmapped)
// with why, so its case is skipped and counted -- a rule that cannot be
// checked exactly is not approximated.
func ifevalRuleFor(id string, kwargs map[string]json.RawMessage) ([]instructionRule, error) {
	stringsOf := func(name string) ([]string, error) {
		values, err := caseStrings(kwargs, name)
		if err != nil {
			return nil, unmappedOperand(id, name, err)
		}
		if len(values) == 0 {
			return nil, unmappedOperand(id, name, errors.New("it names none"))
		}
		return values, nil
	}
	switch id {
	case "keywords:existence":
		values, err := stringsOf("keywords")
		if err != nil {
			return nil, err
		}
		return []instructionRule{{Name: id, Kind: ifevalKeywordsRule, Values: values}}, nil
	case "keywords:forbidden_words":
		values, err := stringsOf("forbidden_words")
		if err != nil {
			return nil, err
		}
		return []instructionRule{{Name: id, Kind: ifevalForbiddenRule, Values: values}}, nil
	case "language:response_language":
		language, err := caseString(kwargs, "language")
		if err != nil {
			return nil, unmappedOperand(id, "language", err)
		}
		rule := instructionRule{Name: id, Kind: ifevalLanguageRule, Values: []string{language}}
		if _, err := compileIFEvalLanguageRule(rule); err != nil {
			return nil, fmt.Errorf("%w: %s: %w", errIFEvalUnmapped, id, err)
		}
		return []instructionRule{rule}, nil
	case "change_case:english_capital":
		return []instructionRule{{Name: id, Kind: ifevalEnglishUpper}}, nil
	case "change_case:english_lowercase":
		return []instructionRule{{Name: id, Kind: ifevalEnglishLower}}, nil
	case "punctuation:no_comma":
		return []instructionRule{{Name: id, Kind: ruleNoComma}}, nil
	case "startend:quotation":
		// Python str.strip whitespace; the native check requires two quotes.
		const space = ifevalSpaceClass + "*"
		return []instructionRule{{Name: id, Kind: ruleRegex, Values: []string{`(?s)^` + space + `".*"` + space + `$`}}}, nil
	case "startend:end_checker":
		var phrase string
		if err := json.Unmarshal(kwargs["end_phrase"], &phrase); err != nil {
			return nil, unmappedOperand(id, "end_phrase", err)
		}
		if phrase == "" {
			return nil, unmappedOperand(id, "end_phrase", errors.New("it is empty"))
		}
		return []instructionRule{{Name: id, Kind: ifevalEndRule, Values: []string{phrase}}}, nil
	case "detectable_format:json_format":
		return []instructionRule{{Name: id, Kind: ifevalJSONRule}}, nil
	default:
		return ifevalStructureFor(id, kwargs)
	}
}

func assembleIFEvalSuite(cases []storeCase) (any, int, error) {
	suite := instructionRulesSuite{
		Kind: instructionRulesKind, Schema: "lm-eval/ifeval/v4.0", Source: "store/ifeval",
	}
	dropped := 0
	for _, entry := range cases {
		if entry.undrawn {
			continue
		}
		prompt, err := caseString(entry.fields, "prompt")
		if err != nil {
			return nil, 0, err
		}
		ids, err := caseStrings(entry.fields, "instruction_id_list")
		if err != nil {
			return nil, 0, err
		}
		var kwargsList []map[string]json.RawMessage
		if raw, present := entry.fields["kwargs"]; present {
			if err := json.Unmarshal(raw, &kwargsList); err != nil {
				return nil, 0, fmt.Errorf("case %s/%d kwargs: %w", entry.entry, entry.ordinal, err)
			}
		}
		rules := make([]instructionRule, 0, len(ids))
		occurrences := make(map[string]int, len(ids))
		mapped := true
		for index, id := range ids {
			kwargs := map[string]json.RawMessage{}
			if index < len(kwargsList) && kwargsList[index] != nil {
				kwargs = kwargsList[index]
			}
			var binding *ifevalParameterBinding
			if bound, present := entry.parameters[id]; present {
				binding = &bound
			}
			ruleSet, err := ifevalRuleWithParameters(id, kwargs, binding)
			if errors.Is(err, errIFEvalUnmapped) {
				mapped = false
				break
			}
			if err != nil {
				return nil, 0, err
			}
			occurrences[id]++
			if occurrences[id] > 1 {
				// Repeated families retain separate operands and verdicts.
				for ruleIndex := range ruleSet {
					rule := &ruleSet[ruleIndex]
					rule.Name = fmt.Sprintf("%s/%d", rule.Name, occurrences[id])
					if rule.Loose != nil {
						rule.Loose.Name = rule.Name
					}
				}
			}
			rules = append(rules, ruleSet...)
		}
		if !mapped || len(rules) == 0 {
			dropped++
			continue
		}
		suite.Cases = append(suite.Cases, instructionRulesCase{
			Name: fmt.Sprintf("%s/%d", entry.entry, entry.ordinal), Prompt: prompt,
			MaxTokens: ifevalDerivedMaxTokens, Rules: rules,
		})
	}
	if len(suite.Cases) == 0 {
		return nil, dropped, errors.New("no IFEval case mapped onto the rule vocabulary")
	}
	return suite, dropped, nil
}

// parsePythonStringList decodes the Python list repr MuSR stores its
// choices as: bracketed, comma-separated, single- or double-quoted
// strings with backslash escapes.
func parsePythonStringList(encoded string) ([]string, error) {
	text := strings.TrimSpace(encoded)
	if len(text) < 2 || text[0] != '[' || text[len(text)-1] != ']' {
		return nil, errors.New("not a bracketed list")
	}
	var values []string
	index := 1
	for index < len(text)-1 {
		for index < len(text)-1 && (text[index] == ' ' || text[index] == ',') {
			index++
		}
		if index >= len(text)-1 {
			break
		}
		quote := text[index]
		if quote != '\'' && quote != '"' {
			return nil, errors.New("list element is not quoted")
		}
		index++
		value := strings.Builder{}
		for index < len(text)-1 && text[index] != quote {
			if text[index] == '\\' && index+1 < len(text)-1 {
				index++
			}
			value.WriteByte(text[index])
			index++
		}
		if index >= len(text)-1 {
			return nil, errors.New("unterminated list element")
		}
		index++
		values = append(values, value.String())
	}
	if len(values) == 0 {
		return nil, errors.New("empty list")
	}
	return values, nil
}

// familyForConversion reports the declared cache family carrying the
// conversion label, so suite derivation binds catalog entries back to
// their field vocabulary.
func familyForConversion(conversion string) (hfCacheFamily, bool) {
	for _, family := range hfCacheFamilies {
		if family.conversion == strings.TrimSpace(conversion) {
			return family, true
		}
	}
	return hfCacheFamily{}, false
}
