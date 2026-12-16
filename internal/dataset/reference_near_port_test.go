package dataset

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/embedding"
	"overgo/internal/pyrepr"
)

// The reference's near-duplicate stages (combine_sharegpt at the pin: embed/conversation.py, dedup/candidates.py,
// calibrate.py, verify.py, related.py and cluster.py, calibration/perturb.py and judge.py, model/record.py's call key;
// SPEC §14, §15 and §17): candidate pairs from vectors and BM25, the similarity limits calibrated by a judge on null,
// constructed and real pairs, the verdicts, the related groups with their split families and withheld bridges, and the
// leader clusters with their flags. No command runs a curation stage yet, so the port waits beside its test for the
// stage runner (internal/curation, to make), as the clean, ingest, exact and lexical ports do. It reuses what the tree
// has: EmbeddingIndex for exact nearest neighbours, the lexical port's BM25 and postings, the calibration
// port's corrected rate, threshold rule, binding and resolver, nearUniform and artifact.EncodeRecordJSON.

// Stage and threshold names as the reference writes them.
const (
	nearCalibrateStage = "near-calibrate"
	relatedStage       = "related-groups"
	nearClusterStage   = "near-cluster"
	minQuestionLimit   = "near-verify.min_question"
	minAnswerLimit     = "near-verify.min_answer"
	minJaccardLimit    = "near-verify.min_jaccard"
	relatedThreshold   = "related-groups.min_question"
	sameQuestionFlag   = "same-question-different-answer"
	sameAnswerFlag     = "same-answer-different-question"
	embeddingsPath     = "/v1/embeddings"
	completionsPath    = "/v1/chat/completions"
	scoreDecimals      = 6
	kindToolCall       = "tool_call"
)

// nearTurn is a kept conversation's turn as the near stages read it (store.py cleaned_turns and kept_turn_hashes):
// its role, kind, cleaned text and that text's hash, and a tool call's name and payload.
type nearTurn struct {
	role, kind, text, textHash string
	toolName, payload          *string
}

// nearConversation is a kept conversation: its id, its primary source's priority and its cleaned turns in order.
type nearConversation struct {
	id       string
	priority int64
	turns    []nearTurn
}

// textTurns are the conversation's text turns of role, in order.
func (conversation nearConversation) textTurns(role string) []nearTurn {
	var found []nearTurn
	for _, turn := range conversation.turns {
		if turn.kind == turnText && turn.role == role {
			found = append(found, turn)
		}
	}
	return found
}

// shape is the conversation's (role, kind) sequence (verify.py shape).
func (conversation nearConversation) shape() []string {
	shape := make([]string, len(conversation.turns))
	for index, turn := range conversation.turns {
		shape[index] = turn.role + "\x00" + turn.kind
	}
	return shape
}

// joinedText is its text turns' texts joined by line feeds (verify.py texts).
func (conversation nearConversation) joinedText() string {
	var texts []string
	for _, turn := range conversation.turns {
		if turn.kind == turnText {
			texts = append(texts, turn.text)
		}
	}
	return strings.Join(texts, "\n")
}

// toolCalls are its tool calls' names and payloads, in order (verify.py tool_calls).
func (conversation nearConversation) toolCalls() []string {
	var calls []string
	for _, turn := range conversation.turns {
		if turn.kind == kindToolCall {
			calls = append(calls, fmt.Sprintf("%v\x00%v", nullable(turn.toolName), nullable(turn.payload)))
		}
	}
	return calls
}

// rendered is the conversation as the judge reads it: "Role: text" for each text turn, joined by line feeds
// (calibrate.py render).
func (conversation nearConversation) rendered() string {
	var lines []string
	for _, turn := range conversation.turns {
		if turn.kind == turnText {
			lines = append(lines, pythonCapitalize(turn.role)+": "+turn.text)
		}
	}
	return strings.Join(lines, "\n")
}

// assistantCharacters are the characters of its cleaned assistant text turns (store.py cluster_order).
func (conversation nearConversation) assistantCharacters() int {
	characters := 0
	for _, turn := range conversation.textTurns(roleAssistant) {
		characters += len([]rune(turn.text))
	}
	return characters
}

// pythonCapitalize is Python's str.capitalize: the first character upper, the rest lower.
func pythonCapitalize(text string) string {
	runes := []rune(text)
	if len(runes) == 0 {
		return text
	}
	return string(unicode.ToTitle(runes[0])) + strings.ToLower(string(runes[1:]))
}

// nearVectorIdentity is the stored text vectors' identity (embed/embed.py VectorIdentity, the embedding_file row) and
// the search identity's other parts (SearchIdentity): the vector key names what the vectors are, the search key binds
// them into a stage's input hash (embed/stage.py vector_binding).
type nearVectorIdentity struct {
	model, form, documentTemplate, documentInstruction string
	dimension, chunkBytes                              int
	queryTemplate, instruction, precision              string
}

// vectorKey is the reference's VectorIdentity.key.
func (identity nearVectorIdentity) vectorKey() (string, error) {
	return canonicalDigest(map[string]any{"model": identity.model, "form": identity.form, "document_template": identity.documentTemplate,
		"document_instruction": identity.documentInstruction, "dimension": identity.dimension, "chunk_bytes": identity.chunkBytes})
}

// searchKey is the reference's SearchIdentity.key.
func (identity nearVectorIdentity) searchKey() (string, error) {
	vectors, err := identity.vectorKey()
	if err != nil {
		return "", err
	}
	return canonicalDigest(map[string]any{"vectors": vectors, "query_template": identity.queryTemplate, "instruction": identity.instruction, "precision": identity.precision})
}

// canonicalDigest is the SHA-256 of a value's canonical JSON (canon.py sha256_hex of canonical_json).
func canonicalDigest(value any) (string, error) {
	encoded, err := artifact.EncodeRecordJSON(value)
	if err != nil {
		return "", err
	}
	return artifact.SHA256Hex(encoded.Bytes()), nil
}

// nearRun is one run's state when its near stages start: the kept conversations, their stored turn vectors, the lexical
// index term-df built over them, the recorded model calls, and the models and identity of its roles.
type nearRun struct {
	conversations map[string]nearConversation
	vectors       map[string][]float32
	identity      nearVectorIdentity
	lexical       *lexicalIndex
	calls         *nearCalls
	embedder      string
	judge         string
	batchSize     int
}

// keptIDs are the kept conversations' ids in order (store.py kept_conversations).
func (run *nearRun) keptIDs() []string { return slices.Sorted(maps.Keys(run.conversations)) }

// keptTurnHashes are the reference's kept_turn_hashes rows: (id, role, cleaned text hash) of every user or assistant
// text turn of a kept conversation, by conversation and turn order.
func (run *nearRun) keptTurnHashes() []any {
	var rows []any
	for _, id := range run.keptIDs() {
		for _, turn := range run.conversations[id].turns {
			if turn.kind == turnText && (turn.role == roleUser || turn.role == roleAssistant) {
				rows = append(rows, []any{id, turn.role, turn.textHash})
			}
		}
	}
	return rows
}

// clusterOrder is near-cluster's order of the kept conversations: source priority descending, characters of cleaned
// assistant text descending, then id (cluster.py, check.py canonical_order).
func (run *nearRun) clusterOrder() []string {
	return slices.SortedFunc(slices.Values(run.keptIDs()), func(left, right string) int {
		a, b := run.conversations[left], run.conversations[right]
		return cmp.Or(cmp.Compare(b.priority, a.priority), cmp.Compare(b.assistantCharacters(), a.assistantCharacters()), strings.Compare(left, right))
	})
}

// turnVectors are the stored vectors of a conversation's text turns of role, in order (verify.py PairReader.vectors).
func (run *nearRun) turnVectors(id, role string) [][]float32 {
	var vectors [][]float32
	for _, turn := range run.conversations[id].textTurns(role) {
		vectors = append(vectors, run.vectors[turn.textHash])
	}
	return vectors
}

// dot is the dot product of two float32 vectors, each product and the sum in float64. The reference takes it in
// float32 (numpy's dot of float32 arrays); the two agree to within the declared tolerance its golden runs compare
// decimals by.
func dot(a, b []float32) float64 {
	var sum float64
	for index := range a {
		sum += float64(a[index]) * float64(b[index])
	}
	return sum
}

// meanDirection is the normalized float64 mean of unit vectors, one vector as it is, stored as float32
// (embed/conversation.py mean_direction).
func meanDirection(vectors [][]float32) []float32 {
	if len(vectors) == 1 {
		return slices.Clone(vectors[0])
	}
	mean := make([]float64, len(vectors[0]))
	for _, vector := range vectors {
		for index, value := range vector {
			mean[index] += float64(value)
		}
	}
	var norm float64
	for index := range mean {
		mean[index] /= float64(len(vectors))
		norm += mean[index] * mean[index]
	}
	norm = math.Sqrt(norm)
	values := make([]float32, len(mean))
	for index, value := range mean {
		values[index] = float32(value / norm)
	}
	return values
}

// conversationVectors are the question and answer vectors of every kept conversation with a user or assistant text
// turn, in id order (embed/conversation.py conversation_vectors): a side the conversation lacks is nil.
type conversationVectors struct {
	ids              []string
	position         map[string]int
	question, answer [][]float32
}

func (run *nearRun) conversationVectors() conversationVectors {
	vectors := conversationVectors{position: map[string]int{}}
	for _, id := range run.keptIDs() {
		questions, answers := run.turnVectors(id, roleUser), run.turnVectors(id, roleAssistant)
		if len(questions)+len(answers) == 0 {
			continue
		}
		vectors.position[id] = len(vectors.ids)
		vectors.ids = append(vectors.ids, id)
		var question, answer []float32
		if len(questions) > 0 {
			question = meanDirection(questions)
		}
		if len(answers) > 0 {
			answer = meanDirection(answers)
		}
		vectors.question = append(vectors.question, question)
		vectors.answer = append(vectors.answer, answer)
	}
	return vectors
}

// combined is each conversation's question and answer vectors side by side, divided by the square root of the sides
// present, a missing side zero (candidates.py combined).
func (vectors conversationVectors) combined(dimension int) [][]float32 {
	rows := make([][]float32, len(vectors.ids))
	for position := range vectors.ids {
		row := make([]float32, 2*dimension)
		sides := 0
		for offset, side := range [][]float32{vectors.question[position], vectors.answer[position]} {
			if side != nil {
				copy(row[offset*dimension:], side)
				sides++
			}
		}
		scale := float32(math.Sqrt(float64(max(sides, 1))))
		for index := range row {
			row[index] /= scale
		}
		rows[position] = row
	}
	return rows
}

// questions are the question vectors, a zero vector for a conversation without one (candidates.py, related.py).
func (vectors conversationVectors) questions(dimension int) [][]float32 {
	rows := make([][]float32, len(vectors.ids))
	for position, question := range vectors.question {
		rows[position] = question
		if question == nil {
			rows[position] = make([]float32, dimension)
		}
	}
	return rows
}

// heldVectors answers an index from vectors it holds by input, refusing any other input.
type heldVectors struct {
	space   embedding.VectorSpace
	vectors map[string][]float32
}

// EmbeddingSpace is the space the held vectors lie in.
func (held heldVectors) EmbeddingSpace() embedding.VectorSpace { return held.space }

// EmbedBatch is the held vector of each input, in order.
func (held heldVectors) EmbedBatch(_ context.Context, inputs []string) ([][]float32, error) {
	vectors := make([][]float32, len(inputs))
	for index, input := range inputs {
		vector, found := held.vectors[input]
		if !found {
			return nil, fmt.Errorf("no vector is held for %s", input)
		}
		vectors[index] = vector
	}
	return vectors, nil
}

// nearestPairs are the pairs of rows where one is among the other's neighbours nearest, at or above floor, keyed by
// position, smaller first, with their similarity (candidates.py nearest_pairs), searched by EmbeddingIndex.
// A zero row (a conversation without a question) has no direction, so it takes no part, as its similarities of zero
// keep it below every floor the reference applies.
func nearestPairs(ctx context.Context, rows [][]float32, ids []string, space embedding.VectorSpace, neighbours int, floor float64) (map[[2]int]float64, error) {
	if len(rows) != len(ids) {
		return nil, errors.New("candidate vectors and members disagree")
	}
	held := heldVectors{space: space, vectors: map[string][]float32{}}
	var members []string
	var positions []int
	for position, row := range rows {
		if !slices.ContainsFunc(row, func(value float32) bool { return value != 0 }) {
			continue
		}
		held.vectors[ids[position]] = row
		members = append(members, ids[position])
		positions = append(positions, position)
	}
	index, err := embedding.NewEmbeddingIndex(space, neighbours)
	if err != nil {
		return nil, err
	}
	if err := index.Admit(ctx, held, members); err != nil {
		return nil, err
	}
	found := map[[2]int]float64{}
	for member := range members {
		nearest, err := index.Nearest(member)
		if err != nil {
			return nil, err
		}
		for _, neighbour := range nearest {
			if score := roundDecimals(neighbour.Score); score >= floor {
				i, j := positions[member], positions[neighbour.Position]
				found[[2]int{min(i, j), max(i, j)}] = score
			}
		}
	}
	return found, nil
}

// roundDecimals is Python's round(value, 6): the float nearest the value's six-decimal rounding.
func roundDecimals(value float64) float64 {
	rounded, err := strconv.ParseFloat(strconv.FormatFloat(value, 'f', scoreDecimals, 64), 64)
	if err != nil {
		panic(err)
	}
	return rounded
}

// decimals writes a value to six places (Python f"{value:.6f}").
func decimals(value float64) string { return strconv.FormatFloat(value, 'f', scoreDecimals, 64) }

// fraction is a decimal string as an exact rational (config.py fraction_value).
func fraction(text string) *big.Rat {
	value, ok := new(big.Rat).SetString(text)
	if !ok {
		panic("not a decimal: " + text)
	}
	return value
}

// fractionFloat is a decimal string as the float nearest it (Python float(Fraction(text))).
func fractionFloat(text string) float64 {
	value, err := strconv.ParseFloat(text, 64)
	if err != nil {
		panic(err)
	}
	return value
}

// nearCandidateSettings are near-candidates' keys (candidates.py config_keys): neighbours per conversation and source,
// the floors of the combined and the question-only searches, and the lexical source's settings.
type nearCandidateSettings struct {
	neighbours                    int
	embeddingFloor, questionFloor string
	lexical                       lexicalSettings
}

// nearCandidate is a candidate pair, smaller id first, with the measure of each source that found it.
type nearCandidate struct {
	a, b               string
	embedding, lexical *float64
}

// row is the pair as a near_candidate row.
func (candidate nearCandidate) row() string {
	measure := func(value *float64) any {
		if value == nil {
			return nil
		}
		return decimals(*value)
	}
	return dumpRow(map[string]any{"a": candidate.a, "b": candidate.b, "embedding": measure(candidate.embedding), "lexical": measure(candidate.lexical)})
}

// candidates are near-candidates' pairs over every kept conversation (candidates.py reduce, a rebuild): the combined
// search, the question-only search adding pairs with their combined similarity, and the lexical pairs, by (a, b).
func (run *nearRun) candidates(ctx context.Context, settings nearCandidateSettings) ([]nearCandidate, error) {
	vectors := run.conversationVectors()
	combined := vectors.combined(run.identity.dimension)
	found, err := nearestPairs(ctx, combined, vectors.ids, embedding.VectorSpace{Modality: "text", Model: run.embedder, Template: "conversation side means", Dimensions: 2 * run.identity.dimension, Numerics: "float32"}, settings.neighbours, fractionFloat(settings.embeddingFloor))
	if err != nil {
		return nil, err
	}
	questionPairs, err := nearestPairs(ctx, vectors.questions(run.identity.dimension), vectors.ids, embedding.VectorSpace{Modality: "text", Model: run.embedder, Template: "question mean", Dimensions: run.identity.dimension, Numerics: "float32"}, settings.neighbours, fractionFloat(settings.questionFloor))
	if err != nil {
		return nil, err
	}
	for pair := range questionPairs {
		if _, held := found[pair]; !held {
			found[pair] = roundDecimals(dot(combined[pair[0]], combined[pair[1]]))
		}
	}
	pairs := map[[2]string]*nearCandidate{}
	at := func(key [2]string) *nearCandidate {
		if pairs[key] == nil {
			pairs[key] = &nearCandidate{a: key[0], b: key[1]}
		}
		return pairs[key]
	}
	for pair, score := range found {
		at([2]string{vectors.ids[pair[0]], vectors.ids[pair[1]]}).embedding = &score
	}
	for key, ratio := range run.lexical.lexicalPairs(run.keptIDs(), settings.lexical) {
		at(key).lexical = &ratio
	}
	var candidates []nearCandidate
	for _, key := range slices.SortedFunc(maps.Keys(pairs), func(left, right [2]string) int {
		return slices.Compare(left[:], right[:])
	}) {
		candidates = append(candidates, *pairs[key])
	}
	return candidates, nil
}

// pairSimilarity is (aligned, s_q, s_a) of two conversations (verify.py PairReader.similarity): whether their turns
// align, and the least similarity over aligned user and over aligned assistant text turns, nil where a side has none.
func (run *nearRun) pairSimilarity(a, b string) (bool, *float64, *float64) {
	if !slices.Equal(run.conversations[a].shape(), run.conversations[b].shape()) {
		return false, nil, nil
	}
	least := func(role string) *float64 {
		left, right := run.turnVectors(a, role), run.turnVectors(b, role)
		if len(left) == 0 || len(left) != len(right) {
			return nil
		}
		value := math.Inf(1)
		for index := range left {
			value = min(value, dot(left[index], right[index]))
		}
		return &value
	}
	return true, least(roleUser), least(roleAssistant)
}

// lexicalFailure is near-verify's checks 1-5, cheapest first (verify.py lexical_failure): the first that fails, or ""
// when all hold, and the idf-weighted Jaccard when it ran.
func (run *nearRun) lexicalFailure(a, b string, minJaccard *big.Rat) (string, *float64) {
	left, right := run.conversations[a], run.conversations[b]
	switch {
	case !slices.Equal(left.shape(), right.shape()):
		return "structure", nil
	case !slices.Equal(numerals(left.joinedText()), numerals(right.joinedText())):
		return "numerals", nil
	case !slices.Equal(entities(left.joinedText()), entities(right.joinedText())):
		return "entities", nil
	case !slices.Equal(left.toolCalls(), right.toolCalls()):
		return "tools", nil
	}
	jaccard := run.weightedJaccard(a, b)
	if fraction(decimals(jaccard)).Cmp(minJaccard) < 0 {
		return "jaccard", &jaccard
	}
	return "", &jaccard
}

// weightedJaccard is the idf-weighted Jaccard of two documents' term sets: the sum of ln(N/df) over shared terms over
// the sum over all their terms, 1 when that is zero (verify.py weighted_jaccard).
func (run *nearRun) weightedJaccard(a, b string) float64 {
	terms := func(id string) map[string]bool {
		held := map[string]bool{}
		for _, posting := range run.lexical.documents[id].terms {
			held[posting.term] = true
		}
		return held
	}
	left, right := terms(a), terms(b)
	union := maps.Clone(left)
	maps.Copy(union, right)
	documents := float64(len(run.lexical.documents))
	var shared, all float64
	for _, term := range slices.Sorted(maps.Keys(union)) {
		idf := math.Log(documents / float64(len(run.lexical.postings[term])))
		all += idf
		if left[term] && right[term] {
			shared += idf
		}
	}
	if all > 0 {
		return shared / all
	}
	return 1
}

// nearLimits are near-verify's three limits as the resolver gives them, decimal strings.
type nearLimits struct {
	minJaccard, minQuestion, minAnswer string
}

// nearVerdict is near-verify's verdict on a candidate pair (verify.py reduce): s_q, s_a and the weighted Jaccard where
// computed, and the first failed check, "" for a verified pair.
type nearVerdict struct {
	a, b            string
	sq, sa, jaccard *float64
	reason          string
}

// row is the verdict as a near_verdict row.
func (verdict nearVerdict) row() string {
	measure := func(value *float64) any {
		if value == nil {
			return nil
		}
		return decimals(*value)
	}
	var reason any
	verified := 1
	if verdict.reason != "" {
		reason, verified = verdict.reason, 0
	}
	return dumpRow(map[string]any{"a": verdict.a, "b": verdict.b, "s_q": measure(verdict.sq), "s_a": measure(verdict.sa), "jaccard": measure(verdict.jaccard),
		"verified": verified, "reason": reason})
}

// verify is near-verify over the candidate pairs in order.
func (run *nearRun) verify(candidates []nearCandidate, limits nearLimits) []nearVerdict {
	verdicts := make([]nearVerdict, 0, len(candidates))
	for _, candidate := range candidates {
		_, sq, sa := run.pairSimilarity(candidate.a, candidate.b)
		reason, jaccard := run.lexicalFailure(candidate.a, candidate.b, fraction(limits.minJaccard))
		if reason == "" {
			switch {
			case sq != nil && fraction(decimals(*sq)).Cmp(fraction(limits.minQuestion)) < 0:
				reason = "question-similarity"
			case sa != nil && fraction(decimals(*sa)).Cmp(fraction(limits.minAnswer)) < 0:
				reason = "answer-similarity"
			}
		}
		verdicts = append(verdicts, nearVerdict{a: candidate.a, b: candidate.b, sq: sq, sa: sa, jaccard: jaccard, reason: reason})
	}
	return verdicts
}

// pythonDigit is Python's \d for one character: a decimal digit of any script.
func pythonDigit(character rune) bool { return unicode.Is(unicode.Nd, character) }

// numerals are a text's runs of digits, sorted (calibration/perturb.py numerals).
func numerals(text string) []string {
	var found []string
	for _, span := range digitRuns([]rune(text)) {
		found = append(found, string([]rune(text)[span[0]:span[1]]))
	}
	slices.Sort(found)
	return found
}

// digitRuns are the spans of a text's runs of digits (perturb.py _NUMERAL).
func digitRuns(text []rune) [][2]int {
	var runs [][2]int
	for at := 0; at < len(text); at++ {
		if !pythonDigit(text[at]) {
			continue
		}
		end := at
		for end < len(text) && pythonDigit(text[end]) {
			end++
		}
		runs = append(runs, [2]int{at, end})
		at = end
	}
	return runs
}

// capitalizedWords are the spans of a text's words of an ASCII capital and one or more ASCII letters standing alone,
// each between word boundaries (perturb.py's \b[A-Z][a-zA-Z]+\b).
func capitalizedWords(text []rune) [][2]int {
	asciiLetter := func(character rune) bool { return character < unicode.MaxASCII && unicode.IsLetter(character) }
	var words [][2]int
	for at := 0; at < len(text); at++ {
		if text[at] < 'A' || text[at] > 'Z' || at > 0 && pythonWord(text[at-1]) {
			continue
		}
		end := at + 1
		for end < len(text) && asciiLetter(text[end]) {
			end++
		}
		if end > at+1 && (end == len(text) || !pythonWord(text[end])) {
			words = append(words, [2]int{at, end})
			at = end - 1
		}
	}
	return words
}

// entities are a text's capitalized words that start neither a sentence nor a line, sorted (perturb.py entities).
func entities(text string) []string {
	runes := []rune(text)
	var found []string
	for _, word := range capitalizedWords(runes) {
		before := strings.TrimRight(string(runes[:word[0]]), " -*")
		if before != "" && !strings.ContainsRune(".!?\n", []rune(before)[len([]rune(before))-1]) {
			found = append(found, string(runes[word[0]:word[1]]))
		}
	}
	slices.Sort(found)
	return found
}

// perturbation is one perturbation type of calibration/perturbations.yaml at the pin: its name and whether it
// preserves the record or changes it.
type perturbation struct {
	name     string
	changing bool
}

// perturbations are calibration/perturbations.yaml's types in its order. The input hash near-calibrate binds holds them
// by name and label, so a different list would part this port's binding from the reference's recorded one.
var perturbations = []perturbation{
	{"whitespace", false}, {"filler_opener", false}, {"filler_closer", false}, {"reformat", false},
	{"altered_numeral", true}, {"inserted_negation", true}, {"swapped_entity", true}, {"deleted_words", true},
	{"shuffled_words", true}, {"inserted_answer_sentence", true},
}

// label is the type's label as the yaml writes it.
func (kind perturbation) label() string {
	if kind.changing {
		return "changing"
	}
	return "preserving"
}

// nearUniform reproduces split.py uniform for each calibration purpose.
func nearUniform(purpose, key string) uint64 {
	sum := sha256.Sum256([]byte(purpose + "\x00" + key))
	return binary.BigEndian.Uint64(sum[:])
}

// perturbationSwaps are perturb.py's SWAPS, the names swapped_entity puts in place of an entity.
var perturbationSwaps = []string{"Paris", "London", "Berlin", "Madrid", "Rome", "Vienna", "Oslo", "Lima", "Cairo", "Tokyo"}

// pythonSpace is Python's \s and str.strip's whitespace for one character.
func pythonSpace(character rune) bool {
	return unicode.IsSpace(character) || character == '\x1c' || character == '\x1d' || character == '\x1e' || character == '\x1f'
}

// perturb applies a perturbation to a text under a key, false when it does not apply (perturb.py FUNCTIONS).
func perturb(kind string, text, key string) (string, bool) {
	runes := []rune(text)
	value := func(purpose string) uint64 { return nearUniform("perturb:"+purpose, key) }
	switch kind {
	case "whitespace":
		var spaces []int
		for index, character := range runes {
			if character == ' ' {
				spaces = append(spaces, index)
			}
		}
		if len(spaces) == 0 {
			return "", false
		}
		at := spaces[value("ws")%uint64(len(spaces))]
		return string(runes[:at]) + "  " + string(runes[at+1:]), true
	case "filler_opener":
		return []string{"Sure. ", "Certainly! ", "Of course. "}[value("opener")%3] + text, true
	case "filler_closer":
		return text + []string{" I hope this helps!", " Let me know if you have any questions."}[value("closer")%2], true
	case "reformat":
		sentences := splitSentencesAtCapitals([]rune(strings.TrimFunc(text, pythonSpace)))
		if len(sentences) < 2 {
			return "", false
		}
		for index := range sentences {
			sentences[index] = "- " + sentences[index]
		}
		return strings.Join(sentences, "\n"), true
	case "altered_numeral":
		runs := digitRuns(runes)
		if len(runs) == 0 {
			return "", false
		}
		run := runs[value("numeral")%uint64(len(runs))]
		number := new(big.Int)
		for _, digit := range runes[run[0]:run[1]] {
			number.Mul(number, big.NewInt(10)).Add(number, big.NewInt(digitValue(digit)))
		}
		number.Add(number, new(big.Int).SetUint64(1+value("delta")%7))
		return string(runes[:run[0]]) + number.String() + string(runes[run[1]:]), true
	case "inserted_negation":
		if end, found := auxiliaryEnd(runes); found {
			return string(runes[:end]) + " not" + string(runes[end:]), true
		}
		first, rest := "", ""
		if len(runes) > 0 {
			first, rest = strings.ToLower(string(runes[:1])), string(runes[1:])
		}
		return "It is not true that " + first + rest, true
	case "swapped_entity":
		held := entities(text)
		var names [][2]int
		for _, word := range capitalizedWords(runes) {
			if slices.Contains(held, string(runes[word[0]:word[1]])) {
				names = append(names, word)
			}
		}
		if len(names) == 0 {
			return "", false
		}
		name := names[value("entity")%uint64(len(names))]
		choices := slices.DeleteFunc(slices.Clone(perturbationSwaps), func(swap string) bool { return swap == string(runes[name[0]:name[1]]) })
		return string(runes[:name[0]]) + choices[value("swap")%uint64(len(choices))] + string(runes[name[1]:]), true
	case "deleted_words":
		words := strings.Split(text, " ")
		if len(words) < 6 {
			return "", false
		}
		var kept []string
		for index, word := range words {
			if nearUniform("perturb:delete", key+":"+strconv.Itoa(index))%10 >= 3 {
				kept = append(kept, word)
			}
		}
		if len(kept) == len(words) {
			kept = words[:len(words)-2]
		}
		return strings.Join(kept, " "), true
	case "shuffled_words":
		words := strings.Split(text, " ")
		if len(words) < 4 || len(slices.Compact(slices.Sorted(slices.Values(words)))) < 2 {
			return "", false
		}
		shuffled := slices.SortedStableFunc(slices.Values(words), func(left, right string) int {
			return cmp.Or(cmp.Compare(nearUniform("perturb:shuffle", key+":"+left), nearUniform("perturb:shuffle", key+":"+right)), strings.Compare(left, right))
		})
		if slices.Equal(shuffled, words) {
			shuffled = append(slices.Clone(words[1:]), words[0])
		}
		return strings.Join(shuffled, " "), true
	case "inserted_answer_sentence":
		return strings.TrimRightFunc(text, pythonSpace) + fmt.Sprintf(" The answer is %d.", 1000+value("answer")%9000), true
	}
	panic("perturbations.yaml names no function " + kind)
}

// digitValue is a decimal digit's value, of any script: Unicode puts each script's digits zero to nine in a row, and
// rows of digits that meet start at a multiple of ten from the first.
func digitValue(digit rune) int64 {
	zero := digit
	for unicode.Is(unicode.Nd, zero-1) {
		zero--
	}
	return int64(digit-zero) % 10
}

// splitSentencesAtCapitals splits a text at each run of whitespace after ., ! or ? and before an ASCII capital or digit
// (perturb.py _SENTENCE, (?<=[.!?])\s+(?=[A-Z0-9])).
func splitSentencesAtCapitals(text []rune) []string {
	var sentences []string
	start := 0
	for at := 1; at < len(text); at++ {
		if !pythonSpace(text[at]) || !strings.ContainsRune(".!?", text[at-1]) {
			continue
		}
		end := at
		for end < len(text) && pythonSpace(text[end]) {
			end++
		}
		if end < len(text) && (text[end] >= 'A' && text[end] <= 'Z' || text[end] >= '0' && text[end] <= '9') {
			sentences = append(sentences, string(text[start:at]))
			start = end
		}
		at = end - 1
	}
	return append(sentences, string(text[start:]))
}

// perturbationAuxiliaries are perturb.py _AUXILIARY's alternatives in its order.
var perturbationAuxiliaries = []string{"is", "are", "was", "were", "can", "could", "does", "do", "did", "will", "would", "should", "must", "has", "have", "had"}

// auxiliaryEnd is where the first auxiliary verb standing alone ends (perturb.py _AUXILIARY.search).
func auxiliaryEnd(text []rune) (int, bool) {
	for at := range text {
		if at > 0 && pythonWord(text[at-1]) {
			continue
		}
		for _, auxiliary := range perturbationAuxiliaries {
			end := at + len(auxiliary)
			if end <= len(text) && string(text[at:end]) == auxiliary && (end == len(text) || !pythonWord(text[end])) {
				return end, true
			}
		}
	}
	return 0, false
}

// perturbedCase is one constructed case: its id (source id and type), the type and the changed text.
type perturbedCase struct {
	id, source string
	kind       perturbation
	text       string
}

// buildCases are every applicable perturbation of every (id, text), in order; a changing type that leaves the text as
// it was makes no case (perturb.py build_cases).
func buildCases(texts [][2]string, kinds []perturbation) []perturbedCase {
	var cases []perturbedCase
	for _, source := range texts {
		for _, kind := range kinds {
			key := source[0] + ":" + kind.name
			changed, applies := perturb(kind.name, source[1], key)
			if !applies || kind.changing && changed == source[1] {
				continue
			}
			cases = append(cases, perturbedCase{id: key, source: source[0], kind: kind, text: changed})
		}
	}
	return cases
}

// nearCalls are a run's recorded model calls (model/record.py model_call rows) by call key. A call no row records is
// refused, as the reference's replay refuses it (CallBook.get in replay mode), and every key asked is counted.
type nearCalls struct {
	responses map[string]string
	asked     map[string]int
}

// errUnrecordedCall is a call the recording does not hold.
var errUnrecordedCall = errors.New("the call was never recorded")

// callKey is the reference's call key: the SHA-256 of the canonical JSON of {model, path, request} (record.py call_key).
func callKey(model, path string, request map[string]any) (string, error) {
	return canonicalDigest(map[string]any{"model": model, "path": path, "request": request})
}

// post is the recorded response to a request.
func (calls *nearCalls) post(model, path string, request map[string]any) (string, error) {
	key, err := callKey(model, path, request)
	if err != nil {
		return "", err
	}
	response, recorded := calls.responses[key]
	if !recorded {
		return "", fmt.Errorf("%s %s call %.12s: %w", model, path, key, errUnrecordedCall)
	}
	calls.asked[key]++
	return response, nil
}

// embedDocuments are documents' vectors under the run's identity (embed/embed.py Embedder.documents): each text
// rendered by the document template, sent in batches of the role's batch size, each response's vectors cut to the
// identity's dimension and renormalized (truncate).
func (run *nearRun) embedDocuments(texts []string) ([][]float32, error) {
	var vectors [][]float32
	for first := 0; first < len(texts); first += run.batchSize {
		batch := texts[first:min(first+run.batchSize, len(texts))]
		inputs := make([]any, len(batch))
		for index, text := range batch {
			inputs[index] = strings.ReplaceAll(run.identity.documentTemplate, "{text}", text)
		}
		response, err := run.calls.post(run.embedder, embeddingsPath, map[string]any{"input": inputs})
		if err != nil {
			return nil, err
		}
		var body struct {
			Data []struct {
				Index     int       `json:"index"`
				Embedding []float64 `json:"embedding"`
			} `json:"data"`
		}
		if err := json.Unmarshal([]byte(response), &body); err != nil {
			return nil, err
		}
		if len(body.Data) != len(batch) {
			return nil, fmt.Errorf("embedding-count: %d vectors for %d inputs", len(body.Data), len(batch))
		}
		slices.SortStableFunc(body.Data, func(left, right struct {
			Index     int       `json:"index"`
			Embedding []float64 `json:"embedding"`
		}) int {
			return cmp.Compare(left.Index, right.Index)
		})
		for _, item := range body.Data {
			if len(item.Embedding) < run.identity.dimension {
				return nil, fmt.Errorf("the model returned %d values, fewer than dimension %d", len(item.Embedding), run.identity.dimension)
			}
			cut := item.Embedding[:run.identity.dimension]
			var norm float64
			for _, value := range cut {
				norm += value * value
			}
			norm = math.Sqrt(norm)
			vector := make([]float32, len(cut))
			for index, value := range cut {
				vector[index] = float32(value / norm)
			}
			vectors = append(vectors, vector)
		}
	}
	return vectors, nil
}

// sameRecordRubric is calibration/rubrics/same_record.yaml's question at the pin, asked in both orders (swap: true).
// The judge's recorded requests hold it, so a different text finds no recorded call.
const sameRecordRubric = "Record A:\n{a}\n\nRecord B:\n{b}\n\nDo Record A and Record B ask the same question and give the same answer? Answer with exactly one word: yes or no."

// judgeVerdict is the judge's answer on a pair (judge.py Verdict): yes or no when it answered consistently, else
// failed or inconsistent.
type judgeVerdict struct {
	label        string
	failed       bool
	inconsistent bool
}

// askJudge puts the same_record question to the judge in both orders (judge.py Judge.ask): an answer that is not yes
// or no is a failure, two orders that disagree are inconsistent.
func (run *nearRun) askJudge(a, b string) (judgeVerdict, error) {
	var answers []string
	for _, order := range [][2]string{{a, b}, {b, a}} {
		content := strings.ReplaceAll(strings.ReplaceAll(sameRecordRubric, "{a}", order[0]), "{b}", order[1])
		request := map[string]any{"messages": []any{map[string]any{"role": roleUser, "content": content}}, "max_tokens": 3, "temperature": 0}
		response, err := run.calls.post(run.judge, completionsPath, request)
		if err != nil {
			return judgeVerdict{}, err
		}
		answer, ok, err := judgeAnswer(response)
		if err != nil {
			return judgeVerdict{}, fmt.Errorf("decode recorded judge answer: %w", err)
		}
		if !ok {
			return judgeVerdict{failed: true}, nil
		}
		answers = append(answers, answer)
	}
	if answers[0] != answers[1] {
		return judgeVerdict{inconsistent: true}, nil
	}
	return judgeVerdict{label: answers[0]}, nil
}

// judgeAnswer is a completion's answer, trimmed of spaces and of . and !, lower case, when it is yes or no
// (model/validate.py completion with allowed answers).
func judgeAnswer(response string) (string, bool, error) {
	var body struct {
		Choices []struct {
			FinishReason *string `json:"finish_reason"`
			Message      struct {
				Content *string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(response), &body); err != nil {
		return "", false, err
	}
	if len(body.Choices) == 0 || body.Choices[0].Message.Content == nil {
		return "", false, nil
	}
	choice := body.Choices[0]
	if strings.TrimFunc(*choice.Message.Content, pythonSpace) == "" || choice.FinishReason != nil && *choice.FinishReason == "length" {
		return "", false, nil
	}
	answer := strings.ToLower(strings.Trim(strings.TrimFunc(*choice.Message.Content, pythonSpace), ".!"))
	return answer, answer == "yes" || answer == "no", nil
}

// stageHash is the reference's hash of a stage's configuration (config.py stage_hash): its keys as the loaded config
// holds them, defaults filled.
func stageHash(stage string, keys map[string]any) (string, error) {
	return canonicalDigest(map[string]any{"stage": stage, "keys": keys})
}

// calibrateSettings are near-calibrate's keys (calibrate.py config_keys).
type calibrateSettings struct {
	nullPairs, cases, perBand, minSample int
	bands                                []string
	target, minYouden, maxChance         string
}

// keys are the settings as the reference's config holds them.
func (settings calibrateSettings) keys() map[string]any {
	bands := make([]any, len(settings.bands))
	for index, band := range settings.bands {
		bands[index] = band
	}
	return map[string]any{"null_pairs": settings.nullPairs, "cases": settings.cases, "bands": bands, "per_band": settings.perBand,
		"target": settings.target, "min_youden": settings.minYouden, "min_sample": settings.minSample, "max_chance": settings.maxChance}
}

// binding is what a producer's outcome on these inputs is bound to (select.py binding): its input hash, the vector
// binding included (stage.py reduce_input), its configuration's hash and its roles' models.
func (run *nearRun) binding(producer string, inputSet map[string]any, keys map[string]any, roles map[string]string) (CalibrationBinding, error) {
	set, err := canonicalDigest(inputSet)
	if err != nil {
		return CalibrationBinding{}, err
	}
	search, err := run.identity.searchKey()
	if err != nil {
		return CalibrationBinding{}, err
	}
	config, err := stageHash(producer, keys)
	if err != nil {
		return CalibrationBinding{}, err
	}
	models := map[string]*string{}
	for role, model := range roles {
		models[role] = &model
	}
	return CalibrationBinding{Producer: producer, Inputs: ProducerInputs{InputSet: set, Vectors: search}.Hash(), Config: config, Roles: models}, nil
}

// calibration is one run of near-calibrate: the binding it ran on, the outcome it records for both limits, the
// threshold rows it writes and the meta row of a refusal.
type calibration struct {
	binding CalibrationBinding
	outcome ThresholdOutcome
	rows    []string
	refused string
}

// calibrationBinding resolves an existing outcome without making new model calls.
func (run *nearRun) calibrationBinding(candidates []nearCandidate, minJaccard string, settings calibrateSettings) (CalibrationBinding, error) {
	pairs := make([]any, len(candidates))
	for index, candidate := range candidates {
		pairs[index] = []any{candidate.a, candidate.b}
	}
	kinds := make([]any, len(perturbations))
	for index, kind := range perturbations {
		kinds[index] = []any{kind.name, kind.label()}
	}
	vectorKey, err := run.identity.vectorKey()
	if err != nil {
		return CalibrationBinding{}, err
	}
	return run.binding(nearCalibrateStage, map[string]any{"identity": vectorKey, "judge": run.judge, "candidates": pairs, "turns": run.keptTurnHashes(),
		"min_jaccard": minJaccard, "cases": kinds}, settings.keys(), map[string]string{"embedder": run.embedder, "judge": run.judge})
}

// calibrate applies the reference's null, constructed and real pairs and the expected-chance constraint.
func (run *nearRun) calibrate(candidates []nearCandidate, minJaccard string, configuredQuestion, configuredAnswer string, settings calibrateSettings) (calibration, error) {
	vectors := run.conversationVectors()
	n := len(vectors.ids)
	binding, err := run.calibrationBinding(candidates, minJaccard, settings)
	if err != nil {
		return calibration{}, err
	}

	// Null: hash-chosen random pairs scored on both sides' vectors.
	order := slices.SortedFunc(slices.Values(slices.Collect(func(yield func(int) bool) {
		for position := range n {
			yield(position)
		}
	})), func(left, right int) int {
		return cmp.Or(cmp.Compare(nearUniform("near-null", vectors.ids[left]), nearUniform("near-null", vectors.ids[right])), strings.Compare(vectors.ids[left], vectors.ids[right]))
	})
	var null []float64
	if n > 1 {
		for _, i := range order[:min(settings.nullPairs, n)] {
			j := (uint64(i) + 1 + nearUniform("near-null-partner", vectors.ids[i])%uint64(n-1)) % uint64(n)
			if vectors.question[i] != nil && vectors.question[j] != nil && vectors.answer[i] != nil && vectors.answer[j] != nil {
				null = append(null, min(dot(vectors.question[i], vectors.question[j]), dot(vectors.answer[i], vectors.answer[j])))
			}
		}
	}
	alpha := func(threshold float64) float64 {
		if len(null) == 0 {
			return 0
		}
		reached := 0
		for _, score := range null {
			if score >= threshold {
				reached++
			}
		}
		return float64(reached) / float64(len(null))
	}
	chance := func(threshold float64) float64 { return alpha(threshold) * float64(n) * float64(n-1) / 2 }

	// Constructed: single-exchange conversations' answers under every perturbation, judged against the original.
	var singles []string
	for _, id := range slices.SortedFunc(slices.Values(vectors.ids), func(left, right string) int {
		return cmp.Or(cmp.Compare(nearUniform("near-cases", left), nearUniform("near-cases", right)), strings.Compare(left, right))
	}) {
		if len(singles) < settings.cases && slices.Equal(run.conversations[id].shape(), []string{roleUser + "\x00" + turnText, roleAssistant + "\x00" + turnText}) {
			singles = append(singles, id)
		}
	}
	sources := make([][2]string, len(singles))
	for index, id := range singles {
		sources[index] = [2]string{id, run.conversations[id].turns[1].text}
	}
	cases := buildCases(sources, perturbations)
	texts := make([]string, len(cases))
	for index, constructed := range cases {
		texts[index] = constructed.text
	}
	constructedVectors, err := run.embedDocuments(texts)
	if err != nil {
		return calibration{}, err
	}
	var positives []float64
	var judge JudgeCounts
	for index, constructed := range cases {
		conversation := run.conversations[constructed.source]
		verdict, err := run.askJudge(conversation.rendered(), "User: "+conversation.turns[0].text+"\nAssistant: "+constructed.text)
		if err != nil {
			return calibration{}, err
		}
		if verdict.label == "" {
			continue
		}
		if !constructed.kind.changing {
			positives = append(positives, dot(run.turnVectors(constructed.source, roleAssistant)[0], constructedVectors[index]))
			judge.Positives++
			if verdict.label == "yes" {
				judge.TruePositives++
			}
		} else {
			judge.Negatives++
			if verdict.label == "no" {
				judge.TrueNegatives++
			}
		}
	}

	// Real: lexically passing candidate pairs per score band, judged.
	type scoredPair struct {
		score float64
		a, b  string
	}
	var scored []scoredPair
	for _, candidate := range candidates {
		aligned, sq, sa := run.pairSimilarity(candidate.a, candidate.b)
		if reason, _ := run.lexicalFailure(candidate.a, candidate.b, fraction(minJaccard)); aligned && sq != nil && sa != nil && reason == "" {
			scored = append(scored, scoredPair{roundDecimals(min(*sq, *sa)), candidate.a, candidate.b})
		}
	}
	var sample []JudgedScore
	for band := range len(settings.bands) - 1 {
		low, high := fractionFloat(settings.bands[band]), fractionFloat(settings.bands[band+1])
		var inBand []scoredPair
		for _, pair := range scored {
			if low <= pair.score && pair.score < high {
				inBand = append(inBand, pair)
			}
		}
		slices.SortFunc(inBand, func(left, right scoredPair) int {
			return cmp.Or(cmp.Compare(nearUniform("near-band", left.a+"|"+left.b), nearUniform("near-band", right.a+"|"+right.b)),
				strings.Compare(left.a, right.a), strings.Compare(left.b, right.b))
		})
		for _, pair := range inBand[:min(settings.perBand, len(inBand))] {
			verdict, err := run.askJudge(run.conversations[pair.a].rendered(), run.conversations[pair.b].rendered())
			if err != nil {
				return calibration{}, err
			}
			if verdict.label != "" {
				sample = append(sample, JudgedScore{Score: pair.score, Yes: verdict.label == "yes"})
			}
		}
	}

	bound := fractionFloat(settings.maxChance)
	rule := ThresholdRule{Target: fractionFloat(settings.target), MinYouden: fractionFloat(settings.minYouden), MinSample: uint64(settings.minSample),
		Admissible: func(value float64) bool { return chance(value) <= bound }}
	inputs, err := bindingValue(binding)
	if err != nil {
		return calibration{}, err
	}
	choice, err := rule.Choose(sample, positives, judge)
	result := calibration{binding: binding}
	if refusal := (&CalibrationRefusal{}); errors.As(err, &refusal) {
		result.outcome, result.refused = RefusedFor(refusal.Reason), refusal.Reason
		evidence := dumpRow(map[string]any{"refused": refusal.Reason, "inputs": inputs})
		for _, limit := range []struct{ name, configured string }{{minQuestionLimit, configuredQuestion}, {minAnswerLimit, configuredAnswer}} {
			result.rows = append(result.rows, dumpRow(map[string]any{"name": limit.name, "value": limit.configured, "status": "uncalibrated", "evidence": evidence}))
		}
		return result, nil
	} else if err != nil {
		return calibration{}, err
	}
	value := pyrepr.Float(choice.Value)
	result.outcome = CalibratedTo(value)
	evidence := dumpRow(map[string]any{
		"null_pairs": len(null), "null_alpha": decimals(alpha(choice.Value)), "expected_chance_matches": decimals(chance(choice.Value)), "documents": n,
		"constructed": map[string]any{"positives": judge.Positives, "negatives": judge.Negatives, "tp": judge.TruePositives, "tn": judge.TrueNegatives},
		"score":       "min(s_q, s_a)", "judge": run.judge, "sampled": choice.Sampled, "judged_yes": choice.JudgedYes,
		"precision": map[string]any{"rate": pyrepr.Float(choice.Precision.Rate), "variance": pyrepr.Float(choice.Precision.Variance), "low": pyrepr.Float(choice.Precision.Low),
			"high": pyrepr.Float(choice.Precision.High), "sensitivity": pyrepr.Float(choice.Precision.Sensitivity), "specificity": pyrepr.Float(choice.Precision.Specificity)},
		"recall": pyrepr.Float(choice.Recall), "inputs": inputs,
	})
	for _, name := range []string{minQuestionLimit, minAnswerLimit} {
		result.rows = append(result.rows, dumpRow(map[string]any{"name": name, "value": value, "status": "calibrated", "evidence": evidence}))
	}
	return result, nil
}

// bindingValue is a binding as the canonical JSON value its evidence holds.
func bindingValue(binding CalibrationBinding) (any, error) {
	return artifact.ParseRecordJSON(canonicalJSON(binding))
}

// relatedSettings are related-groups' keys (related.py config_keys).
type relatedSettings struct {
	neighbours, nullPairs, cases, maxFamily int
	maxChance, minThreshold, tail           string
}

// keys are the settings as the reference's config holds them.
func (settings relatedSettings) keys() map[string]any {
	return map[string]any{"neighbours": settings.neighbours, "null_pairs": settings.nullPairs, "max_chance": settings.maxChance, "min_threshold": settings.minThreshold,
		"tail": settings.tail, "cases": settings.cases, "max_family": settings.maxFamily}
}

// relatedCases are the perturbation types related-groups measures recall on (related.py CONSTRUCTED), in the yaml's order.
var relatedCases = []string{"whitespace", "filler_opener", "reformat", "altered_numeral"}

// tailFit is the exponential model of the null's upper tail (related.py Tail): u the (1 - tail) quantile, k the scores
// above it of m, beta the scale of their excesses.
type tailFit struct {
	u, beta float64
	k, m    int
}

// above is the modelled P(s >= t) for t >= u.
func (fit tailFit) above(threshold float64) float64 {
	share := float64(fit.k) / float64(fit.m)
	switch {
	case fit.beta > 0:
		return share * math.Exp(-(threshold-fit.u)/fit.beta)
	case threshold <= fit.u:
		return share
	}
	return 0
}

// fitTail fits the tail model to the null scores (related.py fit_tail): u is the score at position floor((1 - tail) m)
// in ascending order, beta the median excess over ln 2 (numpy's median: the mean of the middle two of an even count).
func fitTail(scores []float64, tail float64) (tailFit, bool) {
	if len(scores) < 2 {
		return tailFit{}, false
	}
	ordered := slices.Sorted(slices.Values(scores))
	u := ordered[min(len(ordered)-1, int(math.Floor((1-tail)*float64(len(ordered)))))]
	var excess []float64
	for _, score := range ordered {
		if score > u {
			excess = append(excess, score-u)
		}
	}
	fit := tailFit{u: u, k: len(excess), m: len(ordered)}
	if len(excess) > 0 {
		middle := len(excess) / 2
		median := excess[middle]
		if len(excess)%2 == 0 {
			median = (excess[middle-1] + excess[middle]) / 2
		}
		fit.beta = median / math.Ln2
	}
	return fit, true
}

// nullThreshold is the least t, rounded up to six places and at least floor, whose modelled chance groupings are at most
// bound (related.py null_threshold).
func nullThreshold(scores []float64, documents int, bound, floor, tail float64) (float64, tailFit, bool) {
	pairs := float64(documents*(documents-1)) / 2
	fit, fitted := fitTail(scores, tail)
	if !fitted || documents < 2 || fit.k == 0 {
		return floor, fit, fitted
	}
	ratio := float64(fit.k) * pairs / (float64(fit.m) * bound)
	threshold := fit.u
	if ratio > 1 && fit.beta > 0 {
		threshold += fit.beta * math.Log(ratio)
	}
	return max(floor, math.Ceil(threshold*1e6)/1e6), fit, fitted
}

// relatedResult is one run of related-groups: its rows, links, threshold row, binding and the threshold itself.
type relatedResult struct {
	groups, links []string
	threshold     string
	thresholdRow  string
	binding       CalibrationBinding
	family        map[string]string
	withheld      map[string]bool
}

// related is related-groups (related.py reduce and apply): the null's tail model sets the threshold, the question
// search above it gives the links, the leader rule groups them, and the links with the verified near pairs make the
// split families, an oversized one cut at its bridges.
func (run *nearRun) related(ctx context.Context, verdicts []nearVerdict, settings relatedSettings) (relatedResult, error) {
	vectors := run.conversationVectors()
	n := len(vectors.ids)
	var null []float64
	for k := range settings.nullPairs {
		if n < 2 {
			break
		}
		i := nearUniform("related-null-a", strconv.Itoa(k)) % uint64(n)
		j := (i + 1 + nearUniform("related-null-b", strconv.Itoa(k))%uint64(n-1)) % uint64(n)
		if vectors.question[i] != nil && vectors.question[j] != nil {
			null = append(null, roundDecimals(dot(vectors.question[i], vectors.question[j])))
		}
	}
	threshold, fit, fitted := nullThreshold(null, n, fractionFloat(settings.maxChance), fractionFloat(settings.minThreshold), fractionFloat(settings.tail))
	alpha := 0.0
	if len(null) > 0 {
		reached := 0
		for _, score := range null {
			if score >= threshold {
				reached++
			}
		}
		alpha = float64(reached) / float64(len(null))
	}
	chance := 0.0
	if fitted && n >= 2 {
		chance = float64(n*(n-1)) / 2 * fit.above(max(threshold, fit.u))
	}
	found, err := nearestPairs(ctx, vectors.questions(run.identity.dimension), vectors.ids, embedding.VectorSpace{Modality: "text", Model: run.embedder, Template: "question mean", Dimensions: run.identity.dimension, Numerics: "float32"}, settings.neighbours, threshold)
	if err != nil {
		return relatedResult{}, err
	}
	var related [][2]string
	for pair := range found {
		related = append(related, [2]string{vectors.ids[pair[0]], vectors.ids[pair[1]]})
	}
	order := slices.DeleteFunc(run.clusterOrder(), func(id string) bool { _, held := vectors.position[id]; return !held })
	representative := leaderClusters(order, related)
	var near [][2]string
	for _, verdict := range verdicts {
		if verdict.reason == "" {
			near = append(near, [2]string{verdict.a, verdict.b})
		}
	}
	family, withheld, err := splitFamilies(order, slices.Concat(related, near), representative, settings.maxFamily)
	if err != nil {
		return relatedResult{}, err
	}

	// Recall on constructed related pairs: perturbed questions of single-question conversations.
	var sample [][2]string
	for _, id := range slices.SortedFunc(slices.Values(vectors.ids), func(left, right string) int {
		return cmp.Or(cmp.Compare(nearUniform("related-cases", left), nearUniform("related-cases", right)), strings.Compare(left, right))
	}) {
		if users := run.conversations[id].textTurns(roleUser); len(users) == 1 {
			sample = append(sample, [2]string{id, users[0].text})
		}
		if len(sample) >= settings.cases {
			break
		}
	}
	kinds := slices.DeleteFunc(slices.Clone(perturbations), func(kind perturbation) bool { return !slices.Contains(relatedCases, kind.name) })
	cases := buildCases(sample, kinds)
	hits := map[string][]bool{}
	if len(cases) > 0 {
		texts := make([]string, len(cases))
		for index, constructed := range cases {
			texts[index] = constructed.text
		}
		perturbed, err := run.embedDocuments(texts)
		if err != nil {
			return relatedResult{}, err
		}
		for index, constructed := range cases {
			original := vectors.question[vectors.position[constructed.source]]
			hits[constructed.kind.name] = append(hits[constructed.kind.name], dot(original, perturbed[index]) >= threshold)
		}
	}
	recall := map[string]any{}
	for kind, found := range hits {
		reached := 0
		for _, hit := range found {
			if hit {
				reached++
			}
		}
		recall[kind] = decimals(float64(reached) / float64(len(found)))
	}

	vectorKey, err := run.identity.vectorKey()
	if err != nil {
		return relatedResult{}, err
	}
	orderValue, nearValue := make([]any, 0, len(run.keptIDs())), make([]any, 0, len(near))
	for _, id := range run.clusterOrder() {
		orderValue = append(orderValue, id)
	}
	for _, pair := range near {
		nearValue = append(nearValue, []any{pair[0], pair[1]})
	}
	binding, err := run.binding(relatedStage, map[string]any{"identity": vectorKey, "order": orderValue, "turns": run.keptTurnHashes(), "near": nearValue},
		settings.keys(), map[string]string{"embedder": run.embedder})
	if err != nil {
		return relatedResult{}, err
	}
	inputs, err := bindingValue(binding)
	if err != nil {
		return relatedResult{}, err
	}
	u, beta := 0.0, 0.0
	if fitted {
		u, beta = fit.u, fit.beta
	}
	evidence := dumpRow(map[string]any{"rule": "null, exponential tail over the (1 - tail) quantile, scale median(excess)/ln 2", "null_pairs": len(null),
		"tail_u": decimals(u), "tail_beta": decimals(beta), "null_alpha": decimals(alpha), "expected_chance_groupings": decimals(chance),
		"max_chance": settings.maxChance, "documents": n, "recall": recall, "inputs": inputs})
	result := relatedResult{threshold: decimals(threshold), binding: binding, family: family, withheld: withheld}
	result.thresholdRow = dumpRow(map[string]any{"name": relatedThreshold, "value": result.threshold, "status": "calibrated", "evidence": evidence})
	for id, leader := range representative {
		withheldFlag := 0
		if withheld[id] {
			withheldFlag = 1
		}
		result.groups = append(result.groups, dumpRow(map[string]any{"conv_id": id, "representative": leader, "family": family[id], "withheld": withheldFlag}))
	}
	slices.Sort(result.groups)
	for _, pair := range related {
		result.links = append(result.links, dumpRow(map[string]any{"a": pair[0], "b": pair[1]}))
	}
	slices.Sort(result.links)
	return result, nil
}

// leaderClusters assigns every conversation, in order, to the first representative it is paired with, or makes it a
// representative (cluster.py leader_clusters).
func leaderClusters(order []string, pairs [][2]string) map[string]string {
	return appendClusters(order, pairs, nil, nil)
}

// appendClusters keeps earlier assignments whose representative is still assigned, and assigns the others in order to
// the first representative they are paired with, or makes them representatives (cluster.py append_clusters).
func appendClusters(order []string, pairs [][2]string, assigned map[string]bool, clusters map[string]string) map[string]string {
	position := map[string]int{}
	for index, id := range order {
		position[id] = index
	}
	representative := map[string]string{}
	for id := range assigned {
		leader, held := clusters[id]
		if !held {
			leader = id
		}
		if assigned[leader] {
			representative[id] = leader
		}
	}
	partners := map[string][]string{}
	for _, pair := range pairs {
		partners[pair[0]] = append(partners[pair[0]], pair[1])
		partners[pair[1]] = append(partners[pair[1]], pair[0])
	}
	for _, id := range order {
		if _, kept := representative[id]; kept {
			continue
		}
		best := -1
		for _, partner := range partners[id] {
			if leader, held := representative[partner]; held && leader == partner && (best < 0 || position[partner] < best) {
				best = position[partner]
			}
		}
		representative[id] = id
		if best >= 0 {
			representative[id] = order[best]
		}
	}
	return representative
}

// splitFamilies are each conversation's split family and the conversations withheld (related.py families): a family
// is a connected component of the edges, named by its smallest id; in a component larger than maxFamily each
// conversation's family is its piece, and of every edge between two pieces, in order of its ends' positions, the later
// end is withheld unless an end already is.
func splitFamilies(order []string, edges [][2]string, piece map[string]string, maxFamily int) (map[string]string, map[string]bool, error) {
	family, withheld := map[string]string{}, map[string]bool{}
	if len(order) == 0 {
		return family, withheld, nil
	}
	position := map[string]int{}
	records := make([]RelatedRecord, len(order))
	for i, id := range order {
		position[id] = i
		records[i].ID = id
	}
	// Use the same transitive links as released datasets. Each edge
	// contributes a distinct key to exactly its two endpoints.
	for i, edge := range edges {
		a, left := position[edge[0]]
		b, right := position[edge[1]]
		if left && right && a != b {
			key := strconv.Itoa(i)
			records[a].Keys = append(records[a].Keys, key)
			records[b].Keys = append(records[b].Keys, key)
		}
	}
	grouped, err := GroupRelated(records)
	if err != nil {
		return nil, nil, err
	}
	components := map[string][]string{}
	for _, record := range grouped {
		components[record.Group] = append(components[record.Group], record.ID)
	}
	for _, members := range components {
		if len(members) <= maxFamily {
			name := slices.Min(members)
			for _, id := range members {
				family[id] = name
			}
			continue
		}
		inside := map[string]bool{}
		for _, id := range members {
			family[id] = piece[id]
			inside[id] = true
		}
		var crossing [][2]int
		for _, edge := range edges {
			if inside[edge[0]] && inside[edge[1]] && piece[edge[0]] != piece[edge[1]] {
				crossing = append(crossing, [2]int{min(position[edge[0]], position[edge[1]]), max(position[edge[0]], position[edge[1]])})
			}
		}
		slices.SortFunc(crossing, func(left, right [2]int) int {
			return slices.Compare(left[:], right[:])
		})
		for _, edge := range crossing {
			if !withheld[order[edge[0]]] && !withheld[order[edge[1]]] {
				withheld[order[edge[1]]] = true
			}
		}
	}
	return family, withheld, nil
}

// clustering is one run of near-cluster: its near_cluster, near_clustered and flag rows.
type clustering struct {
	clusters, clustered, flags []string
	representative             map[string]string
}

// cluster is near-cluster, a rebuild (cluster.py reduce and apply): leader clusters of the verified pairs in near-cluster's
// order, and the flags of aligned pairs whose questions or answers alone reach their limit.
func (run *nearRun) cluster(verdicts []nearVerdict, limits nearLimits) clustering {
	order := run.clusterOrder()
	var verified [][2]string
	for _, verdict := range verdicts {
		if verdict.reason == "" {
			verified = append(verified, [2]string{verdict.a, verdict.b})
		}
	}
	return clusterRows(order, verified, leaderClusters(order, verified), verdicts, limits)
}

// clusterRows writes a clustering's rows: the members of each cluster of two or more with their representative, every
// conversation assigned, and one flag row per conversation and flag, detail its partners' ids in order.
func clusterRows(order []string, verified [][2]string, representative map[string]string, verdicts []nearVerdict, limits nearLimits) clustering {
	result := clustering{representative: representative}
	members := map[string]int{}
	for _, leader := range representative {
		members[leader]++
	}
	for id, leader := range representative {
		if members[leader] > 1 {
			result.clusters = append(result.clusters, dumpRow(map[string]any{"conv_id": id, "representative": leader}))
		}
	}
	slices.Sort(result.clusters)
	for _, id := range order {
		result.clustered = append(result.clustered, dumpRow(map[string]any{"conv_id": id}))
	}
	slices.Sort(result.clustered)
	partners := map[string]map[string][]string{}
	question, answer := fraction(limits.minQuestion), fraction(limits.minAnswer)
	for _, verdict := range verdicts {
		if verdict.sq == nil || verdict.sa == nil {
			continue
		}
		sameQuestion := fraction(decimals(*verdict.sq)).Cmp(question) >= 0
		sameAnswer := fraction(decimals(*verdict.sa)).Cmp(answer) >= 0
		var flag string
		switch {
		case sameQuestion && !sameAnswer:
			flag = sameQuestionFlag
		case sameAnswer && !sameQuestion:
			flag = sameAnswerFlag
		default:
			continue
		}
		for _, ends := range [][2]string{{verdict.a, verdict.b}, {verdict.b, verdict.a}} {
			if partners[ends[0]] == nil {
				partners[ends[0]] = map[string][]string{}
			}
			if !slices.Contains(partners[ends[0]][flag], ends[1]) {
				partners[ends[0]][flag] = append(partners[ends[0]][flag], ends[1])
			}
		}
	}
	for id, flags := range partners {
		for flag, others := range flags {
			result.flags = append(result.flags, dumpRow(map[string]any{"conv_id": id, "stage": nearClusterStage, "flag": flag, "turn_idx": -1,
				"detail": strings.Join(slices.Sorted(slices.Values(others)), ",")}))
		}
	}
	slices.Sort(result.flags)
	return result
}

// clusterDifferences lists every conversation whose stored representative differs from a canonical rebuild of the
// verified pairs (dedup/check.py differences), as "conversation: stored -> canonical".
func clusterDifferences(order []string, verified [][2]string, stored map[string]string) []string {
	canonical := leaderClusters(order, verified)
	var found []string
	for _, id := range order {
		mine, held := stored[id]
		if !held {
			mine = id
		}
		if mine != canonical[id] {
			found = append(found, id+": "+mine+" -> "+canonical[id])
		}
	}
	return found
}
