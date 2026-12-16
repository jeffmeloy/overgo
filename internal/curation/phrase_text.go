package curation

import (
	"cmp"
	"slices"
	"strings"
	"unicode"

	"overgo/internal/dataset"
	"overgo/internal/unicodenorm"
)

// combine_sharegpt 6dfb8ff6, slop/ngrams.py and match.py. Keep offsets in
// original Unicode characters through normalization, just as cleaning does.
// The same reviewed NFC and lowercase limits as proseTokens apply here.
type phraseToken struct {
	text       string
	start, end int
}

type phraseRun struct {
	tokens   []phraseToken
	sentence int
}

func phraseRuns(chars []rune) ([]phraseRun, []textSentence) {
	segments, sentences := segmentText(chars), splitSentences(chars)
	var runs []phraseRun
	for number, sentence := range sentences {
		for len(segments) > 0 && segments[0].end <= sentence.start {
			segments = segments[1:]
		}
		for _, segment := range segments {
			if segment.start >= sentence.end {
				break
			}
			if segment.kind != segmentProse {
				continue
			}
			start, end := max(segment.start, sentence.start), min(segment.end, sentence.end)
			var run []phraseToken
			for i := start; i < end; {
				if !proseLetter(chars[i]) {
					i++
					continue
				}
				first := i
				i++
				for i < end {
					if !proseLetter(chars[i]) && !(i+1 < end && proseApostrophes.Replace(string(chars[i])) == "'" && proseLetter(chars[i+1])) {
						break
					}
					i++
				}
				run = append(run, phraseToken{normalizedProse(string(chars[first:i])), first, i})
			}
			if len(run) > 0 {
				runs = append(runs, phraseRun{run, number})
			}
		}
	}
	return runs, sentences
}

func normalizedProse(text string) string {
	return proseApostrophes.Replace(pythonLower(unicodenorm.NFC(text)))
}

func proseLetter(c rune) bool {
	return unicode.In(c, unicode.L, unicode.M, unicode.Nd) && c != 'ʼ'
}

// A trie shares the same literal and single-token wildcard edges for reference
// incidence and scoring. Every matching end is reported, including overlaps.
type phraseTrie struct {
	next     map[string]*phraseTrie
	terminal string
}

func (node *phraseTrie) add(phrase string) {
	for word := range strings.FieldsSeq(phrase) {
		if node.next == nil {
			node.next = map[string]*phraseTrie{}
		}
		if node.next[word] == nil {
			node.next[word] = &phraseTrie{}
		}
		node = node.next[word]
	}
	node.terminal = phrase
}

func (node *phraseTrie) matches(run []phraseToken, visit func(string, int)) {
	if node == nil || len(run) == 0 {
		return
	}
	for _, word := range []string{run[0].text, "*"} {
		if next := node.next[word]; next != nil {
			if next.terminal != "" {
				visit(next.terminal, run[0].end)
			}
			next.matches(run[1:], visit)
		}
	}
}

type phraseHit struct {
	turn, start, end int
	phrase           string
}

type phraseDensity struct{ hits, sentences int }

func (d phraseDensity) perThousand(words int) float64 {
	return 1000 * float64(d.hits) / float64(max(1, words))
}

type phraseScores struct {
	hits             []phraseHit
	densities        map[string]phraseDensity
	sentences, words int
}

func (table *phraseTable) score(conversation nearConversation, work *rewriteWork) phraseScores {
	scores := phraseScores{densities: map[string]phraseDensity{phraseReward: {}, phraseHeldOut: {}}}
	for i, turn := range conversation.turns {
		if turn.kind != dataset.TurnText || turn.role != dataset.RoleAssistant {
			continue
		}
		text := []rune(turn.text)
		runs, sentences := phraseRuns(text)
		scores.sentences += len(sentences)
		edits := rewriteTurn{id: conversation.id, index: i, text: turn.text}
		if work != nil && work.totals != nil {
			for _, sentence := range sentences {
				if !sentence.block {
					work.totals[conversation.id]++
				}
			}
		}
		lastReward := -1
		var phrases map[string]bool
		last := map[string]int{}
		for _, span := range runs {
			run := span.tokens
			scores.words += len(run)
			for j, tok := range run {
				table.matcher.matches(run[j:], func(phrase string, end int) {
					key := table.entries[phrase].split
					if work != nil && key == phraseReward {
						if lastReward != span.sentence {
							phrases = work.sentence(&edits, text, sentences, span.sentence)
							lastReward = span.sentence
						}
						phrases[phrase] = true
					}
					density := scores.densities[key]
					density.hits++
					if last[key] != span.sentence+1 {
						density.sentences++
						last[key] = span.sentence + 1
					}
					scores.densities[key] = density
					scores.hits = append(scores.hits, phraseHit{i, tok.start, end, phrase})
				})
			}
		}
		if len(edits.spans) > 0 {
			work.turns = append(work.turns, edits)
		}
	}
	slices.SortFunc(scores.hits, func(a, b phraseHit) int {
		return cmp.Or(cmp.Compare(a.turn, b.turn), cmp.Compare(a.start, b.start), cmp.Compare(a.end, b.end), cmp.Compare(a.phrase, b.phrase))
	})
	return scores
}
