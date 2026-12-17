package curation

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// PhraseEvidence is the fit partition's summary. A development panel never
// publishes the training records, phrases, or individual hit locations.
type PhraseEvidence struct {
	Feedback      *FeedbackEvidence     `json:"feedback,omitempty"`
	SystemPrompts *SystemPromptEvidence `json:"system_prompts,omitempty"`
	Version       string                `json:"version"`
	Reference     string                `json:"reference"`
	Clusters      int                   `json:"clusters"`
	Documents     int                   `json:"reference_documents"`
	Candidates    int                   `json:"candidates"`
	Threshold     string                `json:"threshold"`
	Largest       string                `json:"largest_null_maximum"`
	Halves        [2]int                `json:"halves"`
	Overlap       string                `json:"overlap"`
	Low           bool                  `json:"low_overlap"`
	Sets          map[string]PhraseSet  `json:"sets"`
	RewriteUnits  int                   `json:"rewrite_units"`
	RewriteDigest string                `json:"rewrite_digest"`
	Rewrites      *RewriteEvidence      `json:"rewrites,omitempty"`
}

// PhraseSet counts accepted phrases and their measured density in one split.
type PhraseSet struct {
	Phrases      int     `json:"phrases"`
	Hits         int     `json:"hits"`
	Words        int     `json:"words"`
	Sentences    int     `json:"sentences"`
	SentencesHit int     `json:"sentences_hit"`
	PerThousand  float64 `json:"per_1000"`
}

type phraseTable struct {
	changes map[string]map[int]string
	topics  phraseTopics
	PhraseEvidence
	entries  map[string]*phraseEntry
	accepted [][2]string
	byHalf   [2][]string
	matcher  phraseTrie
}

type phraseEntry struct {
	text, reason, lift, split string
	count, reference, sources int
	delta, z, enrichment      float64
	null                      phraseNull
}

type phraseNull struct{ mean, low, high float64 }

type phraseCluster struct {
	id, source string
	question   []float32
	answers    []phraseRun
	questions  []string
}

// These are the M3 recording's settings from combine_sharegpt 6dfb8ff6,
// SPEC §20. Its stability check rebuilds both halves without changing the
// reference documents, using 99 permutations per half instead of 199.
const (
	phraseReward       = "reward"
	phraseHeldOut      = "held-out"
	phraseMaxN         = 6
	phraseMinCount     = 5
	phraseMinSources   = 2
	phraseTopicBound   = "2.5"
	phraseNeighbours   = 15
	phraseResamples    = 100
	phrasePermutations = 199
	halfPermutations   = 99
)

func (run *nearRun) phraseTable(ctx context.Context, ids []string, representatives map[string]string, vectors conversationVectors) (*phraseTable, error) {
	groups := map[string]*phraseCluster{}
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rep := cmp.Or(representatives[id], id)
		if _, ok := groups[rep]; !ok {
			if _, found := slices.BinarySearch(ids, rep); !found {
				return nil, fmt.Errorf("dataset: phrase representative %q outside fit", rep)
			}
			c := &phraseCluster{id: rep, source: run.conversations[rep].source}
			if index, ok := vectors.position[rep]; ok {
				c.question = vectors.question[index]
			}
			if len(c.question) == 0 {
				c.question = make([]float32, run.identity.dimension)
			}
			groups[rep] = c
		}
		c := groups[rep]
		for _, turn := range run.conversations[id].turns {
			if turn.kind != dataset.TurnText {
				continue
			}
			switch turn.role {
			case dataset.RoleAssistant:
				spans, _ := phraseRuns([]rune(turn.text))
				c.answers = append(c.answers, spans...)
			case dataset.RoleUser:
				c.questions = append(c.questions, turn.text)
			}
		}
	}
	var clusters []*phraseCluster
	var halves [2][]*phraseCluster
	var refs [][]phraseRun
	docs := []any{}
	for _, rep := range slices.Sorted(maps.Keys(groups)) {
		c := groups[rep]
		clusters = append(clusters, c)
		half := artifact.HashUniform("slop-half", rep) % 2
		halves[half] = append(halves[half], c)
		if len(c.questions) != 0 {
			doc := strings.Join(c.questions, "\n\n")
			spans, _ := phraseRuns([]rune(doc))
			docs = append(docs, doc)
			refs = append(refs, spans)
		}
	}
	if len(docs) == 0 {
		return nil, errors.New("dataset: phrase statistics require fit questions")
	}
	table, err := buildPhrases(ctx, clusters, refs, false)
	if err != nil {
		return nil, err
	}
	table.topics.representatives = representatives
	table.Reference, err = canonicalDigest(docs)
	if err != nil {
		return nil, err
	}
	table.Version, err = table.version()
	if err != nil {
		return nil, err
	}
	union := map[string]bool{}
	common := 0
	for i, part := range halves {
		half, err := buildPhrases(ctx, part, refs, true)
		if err != nil {
			return nil, err
		}
		table.Halves[i] = len(part)
		table.byHalf[i] = []string{}
		for _, pair := range half.accepted {
			table.byHalf[i] = append(table.byHalf[i], pair[0])
			if union[pair[0]] {
				common++
			}
			union[pair[0]] = true
		}
	}
	overlap := 1.0
	if len(union) != 0 {
		overlap = float64(common) / float64(len(union))
	}
	// SPEC §20 flags low stability when more phrases appear in only
	// one half than in both. Compare counts before rounding the overlap.
	table.Overlap, table.Low = decimals(overlap), common < len(union)-common
	work, err := run.scorePhrases(ctx, table, ids)
	if err != nil {
		return nil, err
	}
	if run.rewriter != "" {
		table.Rewrites, err = run.replayRewrites(ctx, table, work, ids, rewriteRoundLimit)
		if err != nil {
			return nil, err
		}
	}
	return table, nil
}

func (table *phraseTable) version() (string, error) {
	accepted := make([]any, 0, len(table.accepted))
	for _, pair := range table.accepted {
		accepted = append(accepted, pair[0])
	}
	return canonicalDigest(map[string]any{
		"accepted": accepted, "reference": table.Reference,
		"thresholds": map[string]any{"z": table.Threshold, "topic_bound": phraseTopicBound, "min_sources": phraseMinSources},
		"overrides":  map[string]any{"include": []any{}, "exclude": []any{}},
	})
}

func (run *nearRun) scorePhrases(ctx context.Context, table *phraseTable, ids []string) (*rewriteWork, error) {
	work := newRewriteWork(run.rewriter != "")
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		scores := table.score(run.conversations[id], work)
		for name, d := range scores.densities {
			set := table.Sets[name]
			set.Hits += d.hits
			set.Words += scores.words
			set.Sentences += scores.sentences
			set.SentencesHit += d.sentences
			table.Sets[name] = set
		}
	}
	table.RewriteUnits = len(work.units)
	var err error
	table.RewriteDigest, err = work.units.digest()
	if err != nil {
		return nil, err
	}
	for name, set := range table.Sets {
		set.PerThousand = roundDecimals(phraseDensity{hits: set.Hits}.perThousand(set.Words))
		table.Sets[name] = set
	}
	return work, nil
}

// Keep document indices in cluster order. Consecutive occurrences inside
// one cluster cannot add votes. Masked counts are independent of the literal
// frequency floor since different fillers contribute to the same template.
type phraseCount struct {
	holders     []int
	firstFiller string
	varied      bool
}

// collapseShorter drops a prefix or suffix when this one-word extension
// covers at least nine tenths of its holders (slop/ngrams.py collapse).
func collapseShorter(phrase string, count int, shorterCount func(string) int, kept map[string][]int) {
	for _, short := range [2]string{phrase[:strings.LastIndexByte(phrase, ' ')], phrase[strings.IndexByte(phrase, ' ')+1:]} {
		if n := shorterCount(short); n > 0 && 10*count >= 9*n {
			delete(kept, short)
		}
	}
}

func phraseCandidates(ctx context.Context, clusters []*phraseCluster) (map[string][]int, error) {
	kept := map[string][]int{}
	previous := map[string][]int{}
	for n := 2; n <= phraseMaxN; n++ {
		level := map[string]*phraseCount{}
		add := func(key, filler string, i int) {
			c := level[key]
			if c == nil {
				c = &phraseCount{firstFiller: filler}
				level[key] = c
			}
			if filler != c.firstFiller {
				c.varied = true
			}
			if size := len(c.holders); size == 0 || c.holders[size-1] != i {
				c.holders = append(c.holders, i)
			}
		}
		for i, c := range clusters {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			for _, run := range c.answers {
				var words [phraseMaxN]string
				for at := 0; at+n <= len(run.tokens); at++ {
					for j := range n {
						words[j] = run.tokens[at+j].text
					}
					if n == 2 || previous[strings.Join(words[:n-1], " ")] != nil && previous[strings.Join(words[1:n], " ")] != nil {
						add(strings.Join(words[:n], " "), "", i)
					}
					for j := 1; j < n-1; j++ {
						filler := words[j]
						words[j] = "*"
						add(strings.Join(words[:n], " "), filler, i)
						words[j] = filler
					}
				}
			}
		}
		current := map[string][]int{}
		for key, c := range level {
			if len(c.holders) < phraseMinCount {
				continue
			}
			if c.firstFiller != "" {
				if c.varied {
					kept[key] = c.holders
				}
				continue
			}
			current[key] = c.holders
			kept[key] = c.holders
			collapseShorter(key, len(c.holders), func(short string) int { return len(previous[short]) }, kept)
		}
		previous = current
	}
	return kept, nil
}

func phraseOdds(a, na, r, nr int) (float64, float64) {
	const prior = 10
	weight := prior * float64(a+r) / float64(na+nr)
	if weight == 0 {
		return 0, 0
	}
	left, right := float64(a)+weight, float64(r)+weight
	delta := math.Log(left/max(float64(na+prior-a)-weight, 1e-9)) - math.Log(right/max(float64(nr+prior-r)-weight, 1e-9))
	return delta, delta / math.Sqrt(1/left+1/right)
}

// Hash each label once per draw. The reference breaks ties by key, even
// for reference positions whose decimal string order differs from index order.
type phraseDraw struct {
	keys   []string
	order  []int
	hashes []uint64
	marked []bool
}

func newPhraseDraw(keys []string) phraseDraw {
	return phraseDraw{keys, areaIndices(len(keys)), make([]uint64, len(keys)), make([]bool, len(keys))}
}

func (d phraseDraw) choose(purpose string, n int) []int {
	for i, k := range d.keys {
		d.hashes[i] = artifact.HashUniform(purpose, k)
	}
	slices.SortFunc(d.order, func(i, j int) int {
		if c := cmp.Compare(d.hashes[i], d.hashes[j]); c != 0 {
			return c
		}
		return cmp.Compare(d.keys[i], d.keys[j])
	})
	clear(d.marked)
	for _, i := range d.order[:n] {
		d.marked[i] = true
	}
	return d.order[:n]
}

func phraseCut(ctx context.Context, ids []string, references int, pooled map[string][]int, permutations int) (float64, float64, error) {
	var keys []string
	for _, id := range ids {
		keys = append(keys, "a:"+id)
	}
	for i := range references {
		keys = append(keys, "r:"+strconv.Itoa(i))
	}
	draw := newPhraseDraw(keys)
	maxima := make([]float64, permutations)
	for i := range permutations {
		if err := ctx.Err(); err != nil {
			return 0, 0, err
		}
		draw.choose("slop-null:"+strconv.Itoa(i), len(ids))
		best := math.Inf(-1)
		for _, indices := range pooled {
			n := 0
			for _, k := range indices {
				if draw.marked[k] {
					n++
				}
			}
			_, z := phraseOdds(n, len(ids), len(indices)-n, references)
			best = max(best, z)
		}
		maxima[i] = roundDecimals(best)
	}
	slices.Sort(maxima)
	// The ceiling of the 95th percentile rank (alpha 0.05).
	return maxima[permutations-1-permutations/20], maxima[permutations-1], nil
}

func enrichment(holders []int, nearest [][]int, marked []bool) float64 {
	var total float64
	for _, i := range holders {
		count := 0
		for _, j := range nearest[i] {
			if marked[j] {
				count++
			}
		}
		if len(nearest[i]) > 0 {
			total += float64(count) / float64(len(nearest[i]))
		}
	}
	return total / float64(len(holders))
}

func (d phraseDraw) topicNull(ctx context.Context, count int, nearest [][]int) (phraseNull, error) {
	values := make([]float64, phraseResamples)
	var total float64
	for i := range values {
		if err := ctx.Err(); err != nil {
			return phraseNull{}, err
		}
		chosen := d.choose(fmt.Sprintf("slop-neighbours:%d:%d", count, i), count)
		values[i] = enrichment(chosen, nearest, d.marked)
		total += values[i]
	}
	mean := total / float64(len(values))
	slices.Sort(values)
	// The reference's nearest-rank central 95 percent interval about the mean.
	return phraseNull{mean, values[(len(values)-1)/40] - mean, values[len(values)-1-len(values)/40] - mean}, nil
}

// poolPhrases counts each reference document once per phrase after the
// original holders. Both fit and rewrite audit use the same token runs.
func poolPhrases(ctx context.Context, candidates map[string][]int, refs [][]phraseRun, base int) (map[string][]int, error) {
	var matcher phraseTrie
	pooled := maps.Clone(candidates)
	for text := range candidates {
		matcher.add(text)
	}
	for i, spans := range refs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		doc := base + i
		for _, run := range spans {
			for j := range run.tokens {
				matcher.matches(run.tokens[j:], func(text string, _ int) {
					indices := pooled[text]
					if len(indices) == 0 || indices[len(indices)-1] != doc {
						pooled[text] = append(indices, doc)
					}
				})
			}
		}
	}
	return pooled, nil
}

// Reuse the full fit's neighbours and resampled nulls when checking
// the rewriter's own phrases. A holder votes once per cluster.
type phraseTopics struct {
	clusters        []*phraseCluster
	representatives map[string]string
	refs            [][]phraseRun
	nearest         [][]int
	draw            phraseDraw
	nulls           map[int]phraseNull
}

func (topics *phraseTopics) judge(ctx context.Context, entry *phraseEntry, held []int, cut float64, stability bool) error {
	n := len(held)
	draw, nearest := topics.draw, topics.nearest
	var err error
	sample, ok := topics.nulls[n]
	if !ok {
		sample, err = draw.topicNull(ctx, n, nearest)
		if err != nil {
			return err
		}
		topics.nulls[n] = sample
	}
	clear(draw.marked)
	sources := map[string]bool{}
	for _, i := range held {
		draw.marked[i] = true
		sources[topics.clusters[i].source] = true
	}
	entry.count, entry.sources, entry.null, entry.enrichment = n, len(sources), sample, enrichment(held, nearest, draw.marked)
	lift := 1.0
	if sample.mean > 0 {
		lift = roundDecimals(entry.enrichment / sample.mean)
	} else if entry.enrichment > 0 {
		lift = math.Inf(1)
	}
	entry.lift = decimals(lift)
	if math.IsInf(lift, 1) {
		entry.lift = "inf"
	}
	// Acceptance reads the stored six-place z. The half-table stability
	// check instead uses its unrounded recomputation (slop/stability.py).
	z := entry.z
	if !stability {
		z = roundDecimals(z)
	}
	switch {
	case z <= cut:
		entry.reason = "z-below-threshold"
	case lift >= fractionFloat(phraseTopicBound):
		entry.reason = "topic-dependent"
	case entry.sources < phraseMinSources:
		entry.reason = "too-few-sources"
	default:
		heldOut, err := artifact.HashChosen("phrase-holdout", entry.text, fraction("0.2"))
		if err != nil {
			return err
		}
		entry.split = phraseReward
		if heldOut {
			entry.split = phraseHeldOut
		}
	}
	return nil
}

func buildPhrases(ctx context.Context, clusters []*phraseCluster, refs [][]phraseRun, stability bool) (*phraseTable, error) {
	candidates, err := phraseCandidates(ctx, clusters)
	if err != nil {
		return nil, err
	}
	table := &phraseTable{PhraseEvidence: PhraseEvidence{Clusters: len(clusters), Documents: len(refs), Candidates: len(candidates), Sets: map[string]PhraseSet{phraseReward: {}, phraseHeldOut: {}}}, entries: map[string]*phraseEntry{}}
	if len(candidates) == 0 {
		table.Threshold, table.Largest = "-inf", "-inf"
		return table, nil
	}
	pooled, err := poolPhrases(ctx, candidates, refs, len(clusters))
	if err != nil {
		return nil, err
	}
	ids := make([]string, len(clusters))
	vectors := make([][]float32, len(clusters))
	for i, c := range clusters {
		ids[i], vectors[i] = c.id, c.question
	}
	permutations := phrasePermutations
	if stability {
		permutations = halfPermutations
	}
	cut, largest, err := phraseCut(ctx, ids, len(refs), pooled, permutations)
	if err != nil {
		return nil, err
	}
	table.Threshold, table.Largest = decimals(cut), decimals(largest)

	table.topics = phraseTopics{clusters: clusters, refs: refs, nearest: nearestRows(vectors, min(phraseNeighbours, len(ids)-1)), draw: newPhraseDraw(ids), nulls: map[int]phraseNull{}}
	for _, text := range slices.Sorted(maps.Keys(candidates)) {
		held := candidates[text]
		entry := &phraseEntry{text: text, reference: len(pooled[text]) - len(held)}
		entry.delta, entry.z = phraseOdds(len(held), len(ids), entry.reference, len(refs))
		if err := table.topics.judge(ctx, entry, held, cut, stability); err != nil {
			return nil, err
		}
		if entry.reason == "" {
			table.accept(text, entry.split)
		}
		table.entries[text] = entry
	}
	return table, nil
}

func (table *phraseTable) accept(text, split string) {
	table.accepted = append(table.accepted, [2]string{text, split})
	table.matcher.add(text)
	set := table.Sets[split]
	set.Phrases++
	table.Sets[split] = set
}
