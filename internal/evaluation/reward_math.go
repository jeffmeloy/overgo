package evaluation

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math/big"
	"math/rand/v2"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// DAPO repeats the same question for multiple draws. Strip only the
// publisher's framing before comparing problems with each other and MATH.
const mathStart = "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
const mathEnd = "\n\nRemember to put your answer on its own line after \"Answer:\"."

type MathCensus struct {
	Rows, MalformedRows, RepeatRows                       int
	Distinct, InvalidKey, ConflictingKeys, Held, Eligible int
}

type MathProblem struct {
	ID, Prompt, Problem, key string
	conflict                 bool
}

type mathPool struct {
	counts   MathCensus
	prompts  map[string]*MathProblem
	problems map[string]*MathProblem
}

// Require a bound MATH split in the same catalog whose inputs were
// indexed. An empty evaluation store cannot demonstrate separation.
func HeldMathCases(ctx context.Context, reader artifact.Reader, suites artifact.ID) (uint64, error) {
	catalog, ok, err := benchmarkCatalogCodec().Read(ctx, reader, suites)
	if err != nil || !ok {
		return 0, errors.Join(err, ErrNoBenchmarkCatalog)
	}
	var n uint64
	for _, entry := range catalog.Entries {
		imported, ok, err := dataset.ReadBenchmarkImport(ctx, reader, entry.Dataset)
		if err != nil || !ok {
			return 0, errors.Join(err, fmt.Errorf("evaluation: missing import %s", entry.Name))
		}
		if family, ok := familyForConversion(imported.Spec.Conversion); ok && family.family == "math" {
			n += imported.Count
		}
	}
	if n == 0 {
		return 0, errors.New("evaluation: no held MATH records")
	}
	return n, nil
}

// ReadMathPool checks all distinct problems before sampling. Repetition
// never changes selection odds. A missing or contradictory key on even
// one copy disqualifies the whole problem.
func ReadMathPool(ctx context.Context, path string, seed int64, admit func(MathProblem) (bool, error)) (MathCensus, []MathProblem, error) {
	const prompt, role, key = "prompt.list.element.content", "prompt.list.element.role", "reward_model.ground_truth"
	rows, err := dataset.OpenParquetRows(ctx, path, []string{prompt, role, key}, 4<<30)
	if err != nil {
		return MathCensus{}, nil, err
	}
	var pool mathPool
	for i := range rows.Rows() {
		row, err := rows.Read(ctx, i)
		if err != nil {
			return MathCensus{}, nil, errors.Join(err, rows.Close())
		}
		if row[prompt] == nil || row[role] == nil || *row[role] != "user" {
			pool.counts.Rows++
			pool.counts.MalformedRows++
			continue
		}
		answer := ""
		if row[key] != nil {
			answer = *row[key]
		}
		pool.add(*row[prompt], answer)
	}
	if err := rows.Close(); err != nil {
		return MathCensus{}, nil, err
	}
	return pool.eligible(seed, admit)
}

func (pool *mathPool) add(prompt, key string) {
	pool.counts.Rows++
	p := pool.prompts[prompt]
	if p == nil {
		body, ok := strings.CutPrefix(strings.TrimSpace(prompt), mathStart)
		problem, end := strings.CutSuffix(body, mathEnd)
		folded := strings.Join(strings.Fields(problem), " ")
		if !ok || !end || folded == "" {
			pool.counts.MalformedRows++
			return
		}
		if pool.prompts == nil {
			pool.prompts = make(map[string]*MathProblem)
			pool.problems = make(map[string]*MathProblem)
		}
		p = pool.problems[folded]
		if p == nil {
			p = &MathProblem{ID: fmt.Sprintf("%x", sha256.Sum256([]byte(folded))), Problem: problem, Prompt: prompt, key: exactNumber(key)}
			pool.problems[folded] = p
			pool.prompts[prompt] = p
			return
		}
		pool.prompts[prompt] = p
	}
	pool.counts.RepeatRows++
	if key != p.key {
		if value := exactNumber(key); value == "" || p.key == "" {
			p.key = ""
		} else if p.key != value {
			p.conflict = true
		}
	}
}

func (pool *mathPool) eligible(seed int64, admit func(MathProblem) (bool, error)) (MathCensus, []MathProblem, error) {
	counts := pool.counts
	counts.Distinct = len(pool.problems)
	var problems []MathProblem
	for _, p := range pool.problems {
		switch {
		case p.key == "":
			counts.InvalidKey++
		case p.conflict:
			counts.ConflictingKeys++
		default:
			allowed, err := admit(*p)
			if err != nil {
				return MathCensus{}, nil, err
			}
			if !allowed {
				counts.Held++
				continue
			}
			problems = append(problems, *p)
		}
	}
	counts.Eligible = len(problems)
	slices.SortFunc(problems, func(a, b MathProblem) int { return strings.Compare(a.ID, b.ID) })
	// The same seed on the same eligible set gives the same permutation,
	// independent of map iteration, row order and repeat counts.
	rng := rand.New(rand.NewPCG(uint64(seed), 0))
	rng.Shuffle(len(problems), func(i, j int) { problems[i], problems[j] = problems[j], problems[i] })
	return counts, problems, nil
}

// MathDraws keeps pass share and group informativeness separate. Both
// an all-correct group and an all-wrong group give zero GRPO signal.
type MathDraws struct {
	Seeds                       []int64
	Passed, Truncated, Replayed int
	Tokens, ReplayedTokens      uint64
}

func (d MathDraws) Mixed() bool { return d.Passed > 0 && d.Passed < len(d.Seeds) }

func (p MathProblem) Score(answers []SampledAnswer) MathDraws {
	var result MathDraws
	for _, a := range answers {
		result.Seeds = append(result.Seeds, a.Seed)
		result.Tokens += uint64(len(a.Completion))
		if a.Replayed {
			result.Replayed++
			result.ReplayedTokens += uint64(len(a.Completion))
		}
		if a.End == sampledOutputLimit {
			result.Truncated++
		}
		if p.Correct(a.Text) {
			result.Passed++
		}
	}
	return result
}

// Correct accepts a final Answer line or a complete boxed answer. An
// intermediate calculation, an approximate float or a unit cannot pass.
func (p MathProblem) Correct(response string) bool {
	text := strings.TrimSpace(response)
	line := strings.TrimSpace(text[strings.LastIndexByte(text, '\n')+1:])
	value, label := strings.CutPrefix(line, "Answer:")
	if !label {
		value = line
	}
	value = strings.TrimSpace(value)
	if len(value) >= 2 && value[0] == '$' && value[len(value)-1] == '$' {
		value = strings.TrimSpace(value[1 : len(value)-1])
	}
	if inner, ok := extractBoxed(value); ok && value == "\\boxed{"+inner+"}" {
		value = strings.TrimSpace(inner)
	} else if !label {
		return false
	}
	return p.key != "" && !p.conflict && exactNumber(value) == p.key
}

// DAPO keys are integers, including some wider than 64 bits. Restrict
// big.Rat input to decimal digits, signs and a decimal point or fraction
// bar so exponents and base prefixes cannot change the meaning or cost.
func exactNumber(value string) string {
	value = strings.TrimSpace(value)
	if len(value) == 0 || len(value) > 512 {
		return ""
	}
	sign := ""
	if value[0] == '-' || value[0] == '+' {
		sign, value = value[:1], value[1:]
	}
	if inner, ok := strings.CutPrefix(value, "\\frac{"); ok {
		inner, ok = strings.CutSuffix(inner, "}")
		n, d, split := strings.Cut(inner, "}{")
		if !ok || !split || !decimalDigitsOnly(n) || !decimalDigitsOnly(d) {
			return ""
		}
		value = n + "/" + d
	}
	if n, d, fraction := strings.Cut(value, "/"); fraction {
		if !decimalDigitsOnly(n) || !decimalDigitsOnly(d) {
			return ""
		}
		// Rat.SetString treats a leading zero in a fraction as octal.
		num, _ := new(big.Int).SetString(sign+n, 10)
		den, _ := new(big.Int).SetString(d, 10)
		if den.Sign() == 0 {
			return ""
		}
		return new(big.Rat).SetFrac(num, den).RatString()
	}
	if !decimalDigitsOnly(strings.Replace(value, ".", "", 1)) {
		return ""
	}
	r, ok := new(big.Rat).SetString(sign + value)
	if !ok {
		return ""
	}
	return r.RatString()
}
func decimalDigitsOnly(s string) bool {
	return s != "" && strings.Trim(s, "0123456789") == ""
}
