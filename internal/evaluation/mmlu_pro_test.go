package evaluation

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
)

// mmluProRequestsScript writes the fixture TestMMLUProAsksAsLMEvalDoes reads,
// from lm-eval's own task. It is kept where Python is kept, on the machine
// that ran it and not in git: the fixture is the data.
const mmluProRequestsScript = "scripts/python_golden_references/lm_eval_mmlu_pro_requests.py"

// recordingScorer keeps what it was asked and finds one candidate of each case likeliest.
//   - likeliest = the prompt's length modulo the candidates' count, so the cases of a fixture select apart
//   - a candidate's log-probability falls by one for each place it stands from the likeliest
type recordingScorer struct {
	prompts    *[]string
	candidates *[][]string
}

func (s recordingScorer) ScoreContinuations(_ context.Context, prompt string, candidates []string) ([]sequencescore.Score, error) {
	*s.prompts = append(*s.prompts, prompt)
	*s.candidates = append(*s.candidates, slices.Clone(candidates))
	scores := make([]sequencescore.Score, len(candidates))
	likeliest := len(prompt) % len(candidates)
	for index := range scores {
		scores[index] = sequencescore.Score{LogProbability: -float64(max(index-likeliest, likeliest-index) + 1), Tokens: 1}
	}
	return scores, nil
}

// TestMMLUProAsksAsLMEvalDoes holds what a likelihood scoring of MMLU-Pro
// gives a model to the task the suite is a port of, lm-eval's
// leaderboard_mmlu_pro, as lm-eval itself builds its requests. The task
// writes each choice as a bare letter and leaves the space before it to its
// target delimiter, so what is scored after "Answer:" is " A" and a
// demonstration ends "Answer: A". Scored glued, a letter is whatever token
// the tokenizer has for a colon and a letter together: one rare token for
// most letters and two for some, so that a small model's choice followed its
// tokenizer and not the question.
//
// For documents taken through the test split, the prompt and the candidates
// a likelihood scoring is handed must be lm-eval's context and continuations,
// with no demonstrations, as the store's suite is asked, and with the task's
// own five given as the grouped-choice kind gives a case its demonstrations.
func TestMMLUProAsksAsLMEvalDoes(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(testcheck.FixturePath(t, "fixtures/lm_eval/leaderboard_mmlu_pro_requests.json"))
	if err != nil {
		t.Fatalf("%v; write the fixture with %s", err, mmluProRequestsScript)
	}
	type document struct {
		Question string   `json:"question"`
		Options  []string `json:"options"`
		Answer   int      `json:"answer"`
		Category string   `json:"category"`
	}
	type requests []struct {
		Document      int      `json:"document"`
		Context       string   `json:"context"`
		Continuations []string `json:"continuations"`
	}
	var reference struct {
		TargetDelimiter string              `json:"target_delimiter"`
		Documents       map[string]document `json:"documents"`
		Demonstrations  []document          `json:"demonstrations"`
		Without         requests            `json:"without_demonstrations"`
		WithFive        requests            `json:"with_five_demonstrations"`
	}
	if err := json.Unmarshal(raw, &reference); err != nil || len(reference.Without) == 0 || len(reference.WithFive) != len(reference.Without) {
		t.Fatalf("the fixture holds %d and %d requests: %v", len(reference.Without), len(reference.WithFive), err)
	}
	if reference.TargetDelimiter != targetDelimiter {
		t.Fatalf("lm-eval's target delimiter is %q and overgo's %q", reference.TargetDelimiter, targetDelimiter)
	}
	demonstrations := make([]MultipleChoiceCase, len(reference.Demonstrations))
	for index, demonstration := range reference.Demonstrations {
		letters := make([]string, len(demonstration.Options))
		for at := range letters {
			letters[at] = targetDelimiter + choiceLetters[at]
		}
		demonstrations[index] = MultipleChoiceCase{
			Name: fmt.Sprintf("validation/%d", index), Prompt: letteredPrompt(demonstration.Question, demonstration.Options), Candidates: letters, Answer: demonstration.Answer,
		}
	}
	for shots, asked := range map[int]requests{0: reference.Without, len(demonstrations): reference.WithFive} {
		var cases []storeCase
		for _, request := range asked {
			source, found := reference.Documents[fmt.Sprint(request.Document)]
			if !found {
				t.Fatalf("the fixture asks about document %d and does not hold it", request.Document)
			}
			cases = append(cases, storeCase{entry: "mmlu-pro/" + source.Category + "/test", subset: source.Category, ordinal: request.Document, fields: rawFields(t, map[string]any{
				"question": source.Question, "options": source.Options, "answer_index": source.Answer, "category": source.Category,
			})})
		}
		assembled, _, err := assembleMMLUProSuite(cases, nil)
		testcheck.NoError(t, err)
		suite := assembled.(GroupedChoiceSuite)
		for index := range suite.Cases {
			suite.Cases[index].Demonstrations = demonstrations[:shots]
		}
		compiled := testcheck.Must(CompileGroupedChoice(suite))(t)
		for index, scored := range compiled.Choice.delimited().Cases {
			if scored.Prompt != asked[index].Context || !slices.Equal(scored.Candidates, asked[index].Continuations) {
				t.Errorf("with %d demonstrations, %s is asked as\n%q\nwith candidates %q, where lm-eval asks\n%q\nwith %q",
					shots, scored.Name, scored.Prompt, scored.Candidates, asked[index].Context, asked[index].Continuations)
			}
		}
	}
}

// mmluProProtocol is one protocol MMLU-Pro is asked under, with the identity digests trunk a91b29c42 bound for it through the MMLU-Pro kind.
//   - fixture = one digest for each drawn case of mmluProFixture alone, then one for the fixture whole
//   - store = one digest for each draw of the store's MMLU-Pro cases, and "each" = the digest of every case's digest alone in the catalog's order
type mmluProProtocol struct {
	authorities ExactAuthorities
	fixture     []string
	store       map[string]string
}

// mmluProStoreDatasets are the catalog datasets the store's MMLU-Pro cases were records of where the store digests were pinned.
const mmluProStoreDatasets = "[dataset:sha256:bf1b700749ef7d852dc83b816001fdca1bfae27adb3aa1c3c7d83c90ef5fdee1]"

func mmluProProtocols() map[string]mmluProProtocol {
	raw, chat, reasoned := ListingAuthorities(), ListingAuthorities(), ListingAuthorities()
	chat.Execution.Prompting = PromptingChatTemplate
	reasoned.Execution.Prompting, reasoned.Execution.Reasoning = PromptingReasoning, exploratoryReasoning()
	return map[string]mmluProProtocol{
		PromptingRawCompletion.Label(): {authorities: raw, fixture: []string{
			"fb21a6b7fae6b017509c6a56af877854e94b8699c3759f5cb993ecf9a952d230", "b5e2d400fdcf65bcc2ba2c15606c2b382fcae9d567178f0ff7f958b385e8dddf",
			"d628a39af8b76325ef4a0bba12473c82a3c0b4b7678a4616c67bf2238ee3c4f2", "48b9030798d46f3dc0e4827a22c5660ef44404167029ddd18ea2da8c8ec57a34",
			"06292fdbdc8a07e25750989f0b3b7f4886aa3b935c3e1c1215f4d1a9ab4919e9",
		}, store: map[string]string{
			"share": "bd4044f0f57a7dd079e75a3c6287f8232ea35d037aaf4eb351c449c9f537d247", "whole": "9fc50d3622dbbb2005438b82e66df5b1c8fb996e9d0ab62acb16763125c8028f",
			"spaced": "8616806c494fe754460d023148170e66cd83f0c3962893dc039a148da6141eca", "each": "08887160b1c45faf179830d33e12e004727ffb05baf4d9214534eceab8989c88",
		}},
		PromptingChatTemplate.Label(): {authorities: chat, fixture: []string{
			"9c34c87cbeab10a1ebfe011583684de533d54b5557fde52bb8bc97776453bee0", "060cda59cf3021629f7769798e6a1edda46cbb5f82ccdc3af877212384a196cf",
			"38add0d2640909727a98fb50ae271f255ecea1285b3638ce228f525a67103bbe", "36058bdc913366be92fcada296947fa7ce982e004d3e81dc34ea49e10dcc796d",
			"534239daee002426d66160fcf1cd0f760e89391e0cb8cc3b4c2ac0df3cee51bb",
		}, store: map[string]string{
			"share": "f4824bdcea1a6302595462316dd79c8380bd0c770777b4fd79971bef98c59879", "whole": "45610ba0e4ad4c9e1b056bd10b6574299db83f176cb119a7b8962ef9a5bb39e7",
			"spaced": "b3b4ea9c73d792e08030472ab93473611e4e5c8b119049e7363b94f56cf4b2ec", "each": "e44f9101828b0b6995f45fbcc0fb8dffb02bc388f7f4530daf853b1bbceea96f",
		}},
		PromptingReasoning.Label(): {authorities: reasoned, fixture: []string{
			"23a3977054295e0541c4f4dbe41d910f7697cb4e501eb8aa9c4f64a12afe8431", "6783381b7466d1bd6343f206ffa01cdc4bb19e292cbe0452231e0a5270c5406d",
			"5dcc50eb0019bf7fd4a13bb69886f8174ca0035cd7df9cae4f1d0a47d2094223", "7641de35436b408ee1fa6b03e433f066a93c82eab232504d56552442be854805",
			"25f56749ff91cd91145906a84cdb36978356202fb110a1f906d5ed2f0ab9166b",
		}, store: map[string]string{
			"share": "a11c357ff8e79a0923b9a675f17f9c05666cc2bc965b1668e696d096d33e1419", "whole": "2a1e9f7dab57dce6cf59168ec394749041b8d6496cc96a84fc13ad99f74aa304",
			"spaced": "bd545792898be8098fb8871659d02e47f757c5749391a6b9865c05e1013c3963", "each": "55ae823254e76e41cad79136d25bfc90725d6e10a9ce126acacf14803e5c8011",
		}},
	}
}

// mmluProFixture is store records of MMLU-Pro that vary every field a case is read from.
//   - questions and options with quotes, markup, escapes, a tab, line breaks, padding and characters outside ASCII
//   - two to ten options, answers first, inside and last, three categories one of which two cases share
//   - the last record is left out of the draw, so no suite asks it
func mmluProFixture(t *testing.T) []storeCase {
	t.Helper()
	record := func(category string, ordinal int, question string, options []string, answer int) storeCase {
		return storeCase{entry: "mmlu-pro/" + category + "/test", subset: category, ordinal: ordinal, fields: rawFields(t, map[string]any{
			"question": question, "category": category, "answer_index": answer, "options": options,
		})}
	}
	undrawn := record("law", 4, "Undrawn", []string{"a", "b"}, 0)
	undrawn.undrawn = true
	return []storeCase{
		record("business", 0, "Which of \"these\" is <tagged> & escaped?\nSecond line\tand a tab",
			[]string{"café", "naïve", "日本語", "√2 ≈ 1.414", "a\\b", "<b>bold</b>", "x & y", "  padded  ", "line\nbreak", "last"}, 9),
		record("math", 1, "One plus one?", []string{"three", "two"}, 1),
		record("math", 2, "Which is prime?", []string{" five ", "four", "six"}, 0),
		record("law", 3, "A tort is", []string{"a crime", "a contract", "a statute", "a civil wrong"}, 3),
		undrawn,
	}
}

// mmluProIdentities binds the MMLU-Pro suite of cases as the store's suites are bound and digests its identities.
//   - identities = dataset, split, case profile, scorer, plan, comparison and answers, in that order
//   - answers = what the plan's execution is asked, each candidate after the delimiter as the scorer is handed it
func mmluProIdentities(t *testing.T, cases []storeCase, authorities ExactAuthorities) (string, []artifact.ID) {
	t.Helper()
	assembled, _, err := assembleMMLUProSuite(cases, nil)
	testcheck.NoError(t, err)
	compiled := testcheck.Must(CompileGroupedChoice(assembled.(GroupedChoiceSuite)))(t)
	plan := testcheck.Must(BindMultipleChoice(compiled.Choice, authorities))(t)
	document := testcheck.Must(json.Marshal(assembled))(t)
	if derived, err := CompileSuite(document, authorities); err != nil || derived.Plan().Identity() != plan.Identity() {
		t.Fatalf("the suite compiled from its document binds another plan: %v", err)
	}
	comparison := testcheck.Must(plan.comparisonIdentity())(t)
	scored := compiled.Choice.delimited()
	asked := make([]askedChoice, len(scored.Cases))
	for index, testCase := range scored.Cases {
		asked[index] = askedChoice{Name: testCase.Name, Prompt: testCase.Prompt, Candidates: testCase.Candidates}
	}
	answers := testcheck.Must(plan.observed(asked))(t)
	ids := []artifact.ID{plan.body.Dataset, plan.body.Split, plan.body.CaseProfile, plan.body.Scorer, plan.Identity(), comparison, answers}
	named := make([]string, len(ids))
	for index, id := range ids {
		named[index] = id.String()
	}
	digest := sha256.Sum256([]byte(strings.Join(named, "\n")))
	return hex.EncodeToString(digest[:]), ids
}

// TestMMLUProIsAGroupedChoiceWithItsIdentitiesUnchanged holds that MMLU-Pro asked as a grouped-choice suite with the target delimiter binds what the MMLU-Pro kind bound.
//   - every protocol it is asked under => each case alone and the cases together bind the pinned dataset, case profile, scorer, plan, comparison and answers
//   - the store's MMLU-Pro cases => the same, held under modeltest, where the store is admitted (TestTheStoresMMLUProCasesKeepTheirIdentities)
//   - the scorer is handed each letter after the delimiter, and the answers, observations and category accuracies are the bytes they were
//   - the letters glued to the cue => another plan under raw completion, the same plan under the chat template
//   - a delimiter other than the target delimiter => refused, since the scorer's method could not name it
func TestMMLUProIsAGroupedChoiceWithItsIdentitiesUnchanged(t *testing.T) {
	t.Parallel()
	fixture := mmluProFixture(t)
	protocols := mmluProProtocols()
	for label, protocol := range protocols {
		for index, want := range protocol.fixture {
			cases := fixture
			if index < len(protocol.fixture)-1 {
				cases = fixture[index : index+1]
			}
			if got, ids := mmluProIdentities(t, cases, protocol.authorities); got != want {
				t.Errorf("under %s the fixture's suite %d binds %v, digest %s, want digest %s as the MMLU-Pro kind bound", label, index, ids, got, want)
			}
		}
	}

	raw := protocols[PromptingRawCompletion.Label()].authorities
	assembled, _, err := assembleMMLUProSuite(fixture, nil)
	testcheck.NoError(t, err)
	suite := assembled.(GroupedChoiceSuite)
	compiled := testcheck.Must(CompileGroupedChoice(suite))(t)
	if got := compiled.Choice.suite.Cases[1].Candidates; !slices.Equal(got, []string{"A", "B"}) {
		t.Fatalf("the suite's own candidates are %q, want the bare letters", got)
	}
	glued := suite
	glued.Delimiter = ""
	gluedPlan := testcheck.Must(CompileGroupedChoice(glued))(t)
	for _, asked := range []prompting{PromptingRawCompletion, PromptingChatTemplate} {
		authorities := raw
		authorities.Execution.Prompting = asked
		with, withErr := BindMultipleChoice(compiled.Choice, authorities)
		without, withoutErr := BindMultipleChoice(gluedPlan.Choice, authorities)
		if withErr != nil || withoutErr != nil || (with.identity == without.identity) != (asked == PromptingChatTemplate) {
			t.Errorf("under %s the plan with the delimiter and the plan without it are the same plan: %v (%v, %v)", asked.Label(), with.identity == without.identity, withErr, withoutErr)
		}
	}
	glued.Delimiter = "\t"
	if _, err := CompileGroupedChoice(glued); err == nil {
		t.Error("a suite scored after a tab was compiled, and its scorer's method names the target delimiter")
	}

	plan := testcheck.Must(BindMultipleChoice(compiled.Choice, raw))(t)
	store := overgodbtest.Open(t, t.TempDir())
	publishPlanFixtureAuthorities(t, store, plan)
	var prompts []string
	var candidates [][]string
	report := testcheck.Must(EvaluateGroupedChoice(t.Context(), store, recordingScorer{prompts: &prompts, candidates: &candidates}, compiled, plan))(t)
	if len(prompts) != len(suite.Cases) || prompts[1] != "One plus one?\nA. three\nB. two\nAnswer:" || !slices.Equal(candidates[1], []string{" A", " B"}) {
		t.Fatalf("the scorer was asked %q with %q", prompts, candidates)
	}
	observations := testcheck.Must(json.Marshal(report.Observations))(t)
	groups := testcheck.Must(json.Marshal(report.Groups))(t)
	const (
		pinnedAnswers      = "profile:sha256:3a54c744b08925ed13a89341d16b9d8d324ba20acc35b9d27c44074fd92cbbb1"
		pinnedObservations = "0b4637e4f62fe693ee3ac40d2dd949a992a761b15365c8d7606adec8b704ae98"
		pinnedGroups       = "c985254ee4246f185a648e3f3486c46599d2f66cb645857886370d95d8802bba"
	)
	if digest := sha256.Sum256(observations); report.Answers.String() != pinnedAnswers || hex.EncodeToString(digest[:]) != pinnedObservations {
		t.Errorf("the fixture's answers are %s and its observations %s, want %s and the bytes the MMLU-Pro kind wrote", report.Answers, observations, pinnedAnswers)
	}
	if digest := sha256.Sum256(groups); report.Accuracy != 0.5 || hex.EncodeToString(digest[:]) != pinnedGroups {
		t.Errorf("the fixture reads accuracy %v by category %s, want 0.5 and the bytes the MMLU-Pro kind wrote", report.Accuracy, groups)
	}
}
