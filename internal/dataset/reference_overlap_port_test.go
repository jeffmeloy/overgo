package dataset

import (
	"cmp"
	"maps"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/unicodenorm"
)

// The reference's exact eligibility over many sources (combine_sharegpt dedup/exact.py DedupExact, eval/overlap.py
// EvalOverlap and analysis/tokens.py prose_tokens, at the pin; SPEC §8, §10 and §12): exact and prefix duplicates by
// clean hash, evaluation content kept as evaluation content whatever the priority of a training copy, and training
// conversations sharing text with evaluation text flagged, so the eligible training view leaves out every
// conversation an eval-use source holds or that holds, repeats or overlaps evaluation text. No command runs a
// curation stage yet, so the port waits beside its test for the stage runner (internal/curation, to make), as the
// clean and ingest ports do.

// The flags these stages write (exact.py CONTAINS_EVAL, overlap.py FLAG) and their stages.
const (
	stageDedupExact   = "dedup-exact"
	stageEvalOverlap  = "eval-overlap"
	flagContainsEval  = "contains-eval"
	flagOverlapsEval  = "overlaps-eval"
	sourceUseEval     = "eval"
	evalOverlapRun    = 13 // overlap.py RUN: the run of prose tokens an overlap shares
	evalShortTokensAt = 3  // overlap.py min_short_tokens' default: the shortest prompt checked whole
)

// referenceConversation is what the exact stages read of one conversation: its clean hash, its primary source and
// that source's priority, its cleaned turns, the hashes of its proper prefixes that end on an assistant text turn
// (clean/stage.py prefixes), and the eval-use sources holding any occurrence of it.
type referenceConversation struct {
	id, cleanHash, primarySource string
	priority                     int64
	cleaned                      []ReferenceTurn
	prefixes                     []string
	evalSources                  []string
}

// referenceExact is what dedup-exact and eval-overlap make of the conversations: each one's dup_of and prefix_of
// (empty when unset) and the flags of both stages by conversation.
type referenceExact struct {
	conversations map[string]referenceConversation
	dupOf         map[string]string
	prefixOf      map[string]string
	flags         map[string][]stageFlag
}

// stageFlag is one conversation_flag row of a stage.
type stageFlag struct {
	stage string
	cleanFlag
}

// cleanedConversations cleans every conversation with the registry and reads what the exact stages need of it.
// Eligibility comes from all occurrences: a conversation is eval-held when any occurrence is in an eval-use source,
// whatever its primary source.
func (ingest referenceIngest) cleanedConversations(registry cleanRegistry) (map[string]referenceConversation, error) {
	conversations := map[string]referenceConversation{}
	for id, occurrences := range ingest.conversations {
		cleaned, _, _ := registry.cleanTurns(ingest.storedTurns(id))
		primary := ingest.primary(id)
		conversation, err := cleanedConversation(id, primary.source.Path, primary.source.Priority, cleaned)
		if err != nil {
			return nil, err
		}
		for _, occurrence := range occurrences {
			if occurrence.source.Use == sourceUseEval {
				conversation.evalSources = append(conversation.evalSources, occurrence.source.Path)
			}
		}
		slices.Sort(conversation.evalSources)
		conversation.evalSources = slices.Compact(conversation.evalSources)
		conversations[id] = conversation
	}
	return conversations, nil
}

// cleanedConversation is a conversation of cleaned turns as the exact stages read it, without its eval-use sources: its
// clean hash, the identity of its turns read back without payloads, and the clean hashes of its proper prefixes that end
// on an assistant text turn.
func cleanedConversation(id, primarySource string, priority int64, cleaned []ReferenceTurn) (referenceConversation, error) {
	identity := make([]artifact.RecordTurn, len(cleaned))
	for index, turn := range cleaned {
		identity[index] = artifact.RecordTurn{Role: turn.Role, Kind: turn.Kind, Text: turn.Text, ToolName: turn.ToolName, ToolCallID: turn.ToolCallID}
	}
	cleanHash, err := artifact.ConversationHash(identity)
	if err != nil {
		return referenceConversation{}, err
	}
	conversation := referenceConversation{id: id, cleanHash: cleanHash, primarySource: primarySource, priority: priority, cleaned: cleaned}
	for index, turn := range cleaned[:len(cleaned)-1] {
		if turn.Role == "assistant" && turn.Kind == turnText {
			prefix, err := artifact.ConversationHash(identity[:index+1])
			if err != nil {
				return referenceConversation{}, err
			}
			conversation.prefixes = append(conversation.prefixes, prefix)
		}
	}
	return conversation, nil
}

// exactEligibility runs dedup-exact and then eval-overlap over the conversations, with the evaluation reference
// files' lines (path and contents, in configuration order).
func exactEligibility(conversations map[string]referenceConversation, references []evalReference) referenceExact {
	exact := referenceExact{conversations: conversations, dupOf: map[string]string{}, prefixOf: map[string]string{}, flags: map[string][]stageFlag{}}
	exact.dedup()
	exact.overlap(references)
	return exact
}

// evalHeld says whether an eval-use source holds the conversation.
func (conversation referenceConversation) evalHeld() bool {
	return len(conversation.evalSources) > 0
}

// dedup marks exact duplicates and prefixes (exact.py reduce): within a clean-hash group the kept member is one an
// eval-use source holds, then the higher priority, then the smaller id; a kept conversation whose clean hash is a
// prefix of other kept ones is prefix_of the longest (most turns, then priority, then id), unless it is eval-held,
// when every training conversation holding it is flagged contains-eval instead.
func (exact referenceExact) dedup() {
	groups := map[string][]referenceConversation{}
	for _, conversation := range exact.conversations {
		groups[conversation.cleanHash] = append(groups[conversation.cleanHash], conversation)
	}
	kept := map[string]referenceConversation{}
	for cleanHash, members := range groups {
		slices.SortFunc(members, func(left, right referenceConversation) int {
			return cmp.Or(cmp.Compare(right.heldRank(), left.heldRank()), cmp.Compare(right.priority, left.priority), strings.Compare(left.id, right.id))
		})
		kept[cleanHash] = members[0]
		for _, member := range members[1:] {
			exact.dupOf[member.id] = members[0].id
		}
	}
	containing := map[string][]referenceConversation{}
	for _, conversation := range kept {
		for _, prefix := range conversation.prefixes {
			containing[prefix] = append(containing[prefix], conversation)
		}
	}
	containsEval := map[string][]string{}
	for cleanHash, conversation := range kept {
		longer := containing[cleanHash]
		switch {
		case len(longer) > 0 && conversation.evalHeld():
			for _, other := range longer {
				if !other.evalHeld() {
					containsEval[other.id] = append(containsEval[other.id], conversation.id)
				}
			}
		case len(longer) > 0:
			exact.prefixOf[conversation.id] = slices.MinFunc(longer, func(left, right referenceConversation) int {
				return cmp.Or(cmp.Compare(len(right.cleaned), len(left.cleaned)), cmp.Compare(right.priority, left.priority), strings.Compare(left.id, right.id))
			}).id
		}
	}
	for id, evals := range containsEval {
		slices.Sort(evals)
		exact.flags[id] = append(exact.flags[id], stageFlag{stageDedupExact, cleanFlag{flagContainsEval, -1, strings.Join(slices.Compact(evals), ",")}})
	}
}

// heldRank ranks an eval-held conversation above one that is not.
func (conversation referenceConversation) heldRank() int {
	return map[bool]int{true: 1}[conversation.evalHeld()]
}

// evalReference is one file of the configuration's eval_references: its path as configured and its contents.
type evalReference struct {
	path string
	data []byte
}

// evalText is an evaluation text and the reference it is reported by: "<first eval source>#<conversation id>" or
// "<reference path>:<line number>".
type evalText struct {
	reference, text string
}

// overlap flags every conversation no eval-use source holds that shares a run of evalOverlapRun prose tokens with an
// evaluation text in a text turn, or whose text turn's prose tokens are exactly those of an evaluation prompt too short
// for a run (overlap.py input_set and find_overlaps): the flag sits on the first such turn, with the first evaluation
// text matched in reference order.
func (exact referenceExact) overlap(references []evalReference) {
	var texts, prompts []evalText
	var train []referenceConversation
	for _, id := range slices.Sorted(maps.Keys(exact.conversations)) {
		conversation := exact.conversations[id]
		if !conversation.evalHeld() {
			train = append(train, conversation)
			continue
		}
		reference := conversation.evalSources[0] + "#" + id
		for _, turn := range conversation.cleaned {
			if turn.Kind == turnText && turn.Text != "" {
				texts = append(texts, evalText{reference, turn.Text})
			}
			if turn.Kind == turnText && turn.Role == "user" {
				prompts = append(prompts, evalText{reference, turn.Text})
			}
		}
	}
	for _, file := range references {
		for number, line := range pythonLines(string(file.data)) {
			if pythonStrip(line) != "" {
				line := evalText{file.path + ":" + strconv.Itoa(number+1), strings.TrimRight(line, "\r\n")}
				texts, prompts = append(texts, line), append(prompts, line)
			}
		}
	}
	runs, short := map[string]string{}, map[string]string{}
	for _, text := range texts {
		for _, run := range tokenRuns(proseTokens(text.text)) {
			if _, seen := runs[run]; !seen {
				runs[run] = text.reference
			}
		}
	}
	for _, prompt := range prompts {
		tokens := proseTokens(prompt.text)
		if _, seen := short[tokenKey(tokens)]; !seen && len(tokens) >= evalShortTokensAt && len(tokens) < evalOverlapRun {
			short[tokenKey(tokens)] = prompt.reference
		}
	}
	for _, conversation := range train {
		for index, turn := range conversation.cleaned {
			text := map[bool]string{true: turn.Text}[turn.Kind == turnText]
			tokens := proseTokens(text)
			hit := ""
			for _, run := range tokenRuns(tokens) {
				if hit = runs[run]; hit != "" {
					break
				}
			}
			if hit == "" {
				hit = short[tokenKey(tokens)]
			}
			if hit != "" {
				exact.flags[conversation.id] = append(exact.flags[conversation.id], stageFlag{stageEvalOverlap, cleanFlag{flagOverlapsEval, index, hit}})
				break
			}
		}
	}
}

// pythonLines are a text's lines as Python iterates a file opened with newline="": each ends after a line feed, a
// carriage return and line feed, or a carriage return alone, and keeps its ending.
func pythonLines(text string) []string {
	var lines []string
	for len(text) > 0 {
		end := strings.IndexAny(text, "\r\n")
		switch {
		case end < 0:
			end = len(text)
		case strings.HasPrefix(text[end:], "\r\n"):
			end += 2
		default:
			end++
		}
		lines, text = append(lines, text[:end]), text[end:]
	}
	return lines
}

// tokenKey is a token sequence as one key: the tokens joined by U+001F, the separator the reference hashes.
func tokenKey(tokens []string) string {
	return strings.Join(tokens, "\x1f")
}

// tokenRuns are the keys of every run of evalOverlapRun consecutive tokens.
func tokenRuns(tokens []string) []string {
	var runs []string
	for start := 0; start+evalOverlapRun <= len(tokens); start++ {
		runs = append(runs, tokenKey(tokens[start:start+evalOverlapRun]))
	}
	return runs
}

// proseApostrophes are the apostrophes tokens.py makes straight.
var proseApostrophes = strings.NewReplacer("’", "'", "‘", "'", "ʼ", "'", "＇", "'", "′", "'")

// tokenCharacter is a letter, a combining mark or a decimal digit (tokens.py _is_token_char).
func tokenCharacter(character rune) bool {
	return unicode.In(character, unicode.L, unicode.M, unicode.Nd)
}

// proseTokens are the tokens of a text's prose segments (tokens.py prose_tokens): each prose segment normalized,
// lowercased and its apostrophes made straight, then cut into maximal runs of token characters, an apostrophe between
// two of them joining them.
func proseTokens(text string) []string {
	characters := []rune(text)
	var tokens []string
	for _, segment := range segmentText(characters) {
		if segment.kind != segmentProse {
			continue
		}
		normalized := []rune(proseApostrophes.Replace(pythonLower(unicodenorm.NFC(string(characters[segment.start:segment.end])))))
		var current []rune
		for index, character := range normalized {
			switch {
			case tokenCharacter(character):
				current = append(current, character)
			case character == '\'' && len(current) > 0 && index+1 < len(normalized) && tokenCharacter(normalized[index+1]):
				current = append(current, character)
			case len(current) > 0:
				tokens, current = append(tokens, string(current)), nil
			}
		}
		if len(current) > 0 {
			tokens = append(tokens, string(current))
		}
	}
	return tokens
}

// pythonLower is Python's str.lower for the one unconditional multi-character mapping, capital I with dot above, and
// the simple lowercase mapping elsewhere.
func pythonLower(text string) string {
	return strings.ToLower(strings.ReplaceAll(text, "İ", "i̇"))
}

// trainView is the explicit eligible training view of the exact facts: the kept conversations (no dup_of, no
// prefix_of) that no eval-use source holds and that carry neither contains-eval nor overlaps-eval, sorted.
func (exact referenceExact) trainView() []string {
	var view []string
	for id, conversation := range exact.conversations {
		if conversation.evalHeld() || exact.dupOf[id] != "" || exact.prefixOf[id] != "" || len(exact.flags[id]) > 0 {
			continue
		}
		view = append(view, id)
	}
	slices.Sort(view)
	return view
}
