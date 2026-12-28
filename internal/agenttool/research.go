package agenttool

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/strictjson"
)

// ResearchProtocol is supplied by the host, never by a tool call. Each key
// in Listen grants one saved recognition run for one exact audio file.
type ResearchProtocol struct {
	Corpus  artifact.ID                 `json:"corpus"`
	Index   artifact.ID                 `json:"index"`
	Context int                         `json:"context_tokens"`
	Prompt  int                         `json:"prompt_tokens"`
	Answer  int                         `json:"answer_tokens"`
	Calls   int                         `json:"calls"`
	View    bool                        `json:"view,omitempty"`
	Listen  map[artifact.ID]artifact.ID `json:"listen,omitempty"`
}

// ResearchGrant records the host protocol and the policy window that identifies its manuals.
type ResearchGrant struct {
	ResearchProtocol
	Window uint64
}

func searchDeclaration() Manual {
	return Manual{Name: "search", Description: "Search local documents by query. Cite the returned snippet with its source revision and passage coordinates.", Arguments: []Field{{Name: "query", Kind: FieldString, Required: true}}}
}

func (g ResearchGrant) bind(m Manual) (Manual, error) {
	id, err := artifact.JSONID(artifact.KindProfile, g)
	if err != nil {
		return Manual{}, err
	}
	m.Transport.Kind, m.Effect = TransportBuiltin, EffectInspection
	m.Ceiling.Targets = []EffectTargetBinding{{Scope: EffectScopeRepository, Value: g.Corpus.String()}, {Scope: EffectScopeRepository, Value: id.String()}}
	if m.Name == "search" {
		m.Research = &g
	}
	return NewManual(m)
}

// HeardWords reads source-bound speech outputs. The speech runtime depends
// on the tool executor, so the application supplies its reader here.
type HeardWords func(context.Context, artifact.Reader, artifact.ID, artifact.ID, uint64) ([]recipecontract.AttributedWord, error)

type researchSession struct {
	store  artifact.Reader
	corpus artifact.ID
	rank   func(string) []curation.LexicalHit
	assets map[string]dataset.Asset
	urls   map[string]string
	limit  int
	window uint64
	runs   map[artifact.ID]artifact.ID
	heard  HeardWords
	// The executor serializes listen calls. Keep only the current recording.
	audio   artifact.ID
	samples uint64
	words   []heardWord
}

type heardWord struct {
	Word     recipecontract.AlignedText `json:"word"`
	Speakers []int                      `json:"speakers"`
}

func (g ResearchGrant) open(ctx context.Context, store artifact.Reader) (*researchSession, error) {
	p, window := g.ResearchProtocol, g.Window
	if ctx == nil || store == nil || p.Calls <= 0 || p.Prompt <= 0 || p.Answer <= 0 || p.Context <= p.Prompt || p.Context-p.Prompt <= p.Answer {
		return nil, errors.New("research: require a call budget and context beyond prompt and answer")
	}
	if len(p.Listen) != 0 && window == 0 {
		return nil, errors.New("research: listen needs the transcription policy")
	}
	// One byte per remaining token is conservative for byte fallback.
	s := researchSession{
		store: store, corpus: p.Corpus, assets: map[string]dataset.Asset{}, urls: map[string]string{},
		limit:  min(artifact.MaxContentBytes, p.Context-p.Prompt-p.Answer),
		window: window, runs: maps.Clone(p.Listen),
	}
	unseen := maps.Clone(p.Listen)
	rank, err := curation.OpenDocumentSearch(ctx, store, p.Corpus, p.Index, func(a dataset.Asset, d dataset.SearchDocument) {
		url := "local://" + a.Artifact.DigestHex()
		s.assets[url], s.urls[d.Name] = a, url
		if d.Samples > 0 && unseen[d.Media].Kind() == artifact.KindRun {
			delete(unseen, d.Media)
		}
	})
	if err != nil {
		return nil, err
	}
	if len(unseen) != 0 {
		return nil, errors.New("research: recording or run outside assigned corpus")
	}
	s.rank = rank
	return &s, nil
}

// NewResearchTools gives one session its own executor and one call counter
// shared by all inspections. Bind both the grant and the transcription
// policy window into manual identity to reject stale catalog bindings.
func NewResearchTools(ctx context.Context, store artifact.Reader, p ResearchProtocol, window uint64, heard HeardWords) (*Executor, []Manual, error) {
	if len(p.Listen) != 0 && heard == nil {
		return nil, nil, errors.New("research: listen needs a timing reader")
	}
	grant := ResearchGrant{p, window}
	s, err := grant.open(ctx, store)
	if err != nil {
		return nil, nil, err
	}
	s.heard = heard
	text := func(name string) Field { return Field{Name: name, Kind: FieldString, Required: true} }
	number := func(name string) Field { return Field{Name: name, Kind: FieldInteger, Required: true} }
	manuals := []Manual{
		searchDeclaration(),
		{Name: "webterminal", Description: "Read a local document with browse URL. Optionally append | head -n N, | sed -n 'N,Mp' or | rg -n -i 'term|term'. Each passage is one line.", Arguments: []Field{text("command")}},
	}
	if p.View {
		manuals = append(manuals, Manual{Name: "view", Description: "Read a PNG frame from the saved visual at a local URL. Frame numbers start at zero, two per second.", Arguments: []Field{text("url"), number("frame")}})
	}
	if len(p.Listen) > 0 {
		manuals = append(manuals, Manual{Name: "listen", Description: fmt.Sprintf("Read heard words and recording-local speaker numbers within one passage at a local URL. Absolute start inclusive, end exclusive, at most %d samples.", window), Arguments: []Field{text("url"), number("start_sample"), number("end_sample")}})
	}
	e := NewExecutor()
	e.allowed = make(map[string]artifact.ID)
	var used researchCalls
	for i, m := range manuals {
		manuals[i], err = grant.bind(m)
		if err != nil {
			return nil, nil, err
		}
		e.allowed[m.Name] = manuals[i].ID
		err = e.registerBuiltin(m.Name, func(ctx context.Context, raw json.RawMessage) (json.RawMessage, error) {
			if err := used.take(p.Calls); err != nil {
				return nil, err
			}
			return s.read(ctx, m.Name, raw)
		})
		if err != nil {
			return nil, nil, err
		}
	}
	return e, manuals, nil
}

func (s *researchSession) read(ctx context.Context, name string, raw json.RawMessage) (json.RawMessage, error) {
	var q struct {
		Query, Command, URL string
		Frame               int
		Start               uint64 `json:"start_sample"`
		End                 uint64 `json:"end_sample"`
	}
	if err := strictjson.DecodeBytes(raw, &q); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if name == "search" {
		return s.search(ctx, q.Query)
	}
	var selectLine func(int, string) bool
	if name == "webterminal" {
		var err error
		q.URL, selectLine, err = browse(q.Command)
		if err != nil {
			return nil, err
		}
	}
	a, ok := s.assets[q.URL]
	if !ok {
		return nil, errors.New("research: URL outside assigned corpus")
	}
	d, err := a.ReadSearch(ctx, s.store)
	if err != nil {
		return nil, err
	}
	switch name {
	case "webterminal":
		page := researchPage{limit: s.limit}
		for i, p := range d.Passages {
			if selectLine(i+1, p.Text) && !page.add(struct {
				dataset.PassageLocator
				Label string `json:"label"`
				Text  string `json:"text"`
			}{a.Locate(i+1, p), p.Label, p.Text}) {
				break
			}
		}
		return page.result()
	case "view":
		if !d.Media.Valid() || d.Samples != 0 || q.Frame < 0 {
			return nil, errors.New("view: invalid visual or frame")
		}
		return s.view(ctx, d.Media, q.Frame)
	case "listen":
		run, ok := s.runs[d.Media]
		if !ok || q.Start >= q.End || q.End-q.Start > s.window || !slices.ContainsFunc(d.Passages, func(p dataset.Passage) bool { return q.Start >= p.Start && q.End <= p.End }) {
			return nil, errors.New("listen: recording or interval outside assigned passage and policy")
		}
		return s.listen(ctx, run, d, q.Start, q.End)
	}
	return nil, errors.New("research: unknown inspection")
}

func (s *researchSession) view(ctx context.Context, id artifact.ID, frame int) (json.RawMessage, error) {
	body, err := artifact.RequireTypedContent(ctx, s.store, id)
	if err != nil {
		return nil, err
	}
	// Qwen3.5-4B model card, video sampling default (fps=2).
	const fps = 2
	img, err := media.DecodeSampledFrame(ctx, body.Data, body.Descriptor.MediaType, fps, frame)
	if err != nil {
		return nil, err
	}
	// Fit the display aspect to the byte allowance for raw RGB in
	// base64 (four bytes per pixel). Check the actual encoded PNG,
	// including its headers and JSON, before returning any pixels.
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	if scale := math.Sqrt(float64(s.limit) / float64(w*h*4)); scale < 1 {
		w, h = max(1, int(float64(w)*scale)), max(1, int(float64(h)*scale))
		img = media.ResizeBicubic(img, w, h)
	}
	var picture bytes.Buffer
	if err := png.Encode(&picture, img); err != nil {
		return nil, err
	}
	out, err := json.Marshal(struct {
		Frame int    `json:"frame"`
		FPS   int    `json:"fps"`
		PNG   []byte `json:"png"`
	}{frame, fps, picture.Bytes()})
	if len(out) > s.limit {
		return nil, errResearchLimit
	}
	return out, err
}

func (s *researchSession) listen(ctx context.Context, run artifact.ID, d dataset.SearchDocument, start, end uint64) (json.RawMessage, error) {
	if s.audio != d.Media || s.samples != d.Samples {
		words, err := s.heard(ctx, s.store, run, d.Media, d.Samples)
		if err != nil {
			return nil, err
		}
		// Number labels once in recording order, so windows agree even
		// if their first audible speakers differ.
		labels := map[string]int{}
		s.words = make([]heardWord, len(words))
		for i, w := range words {
			speakers := make([]int, len(w.Speakers))
			for j, label := range w.Speakers {
				if labels[label] == 0 {
					labels[label] = len(labels) + 1
				}
				speakers[j] = labels[label]
			}
			s.words[i] = heardWord{w.Word, speakers}
		}
		s.audio, s.samples = d.Media, d.Samples
	}
	page := researchPage{limit: s.limit}
	first, _ := slices.BinarySearchFunc(s.words, start, func(w heardWord, start uint64) int { return cmp.Compare(w.Word.Span.Start, start) })
	for _, w := range s.words[first:] {
		if w.Word.Span.End > end || !page.add(w) {
			break
		}
	}
	return page.result()
}

// DR-Tulu2 9ef5fd0 general-web trains query-only search with ten leads.
// Limit each snippet to its first line and its share of the page.
func (s *researchSession) search(ctx context.Context, query string) (json.RawMessage, error) {
	if strings.TrimSpace(query) == "" {
		return nil, errors.New("search: empty query")
	}
	const leads = 10
	page := researchPage{limit: s.limit}
	hits := s.rank(query)
	for _, hit := range hits[:min(len(hits), leads)] {
		url := s.urls[hit.Name]
		a := s.assets[url]
		d, err := a.ReadSearch(ctx, s.store)
		if err != nil {
			return nil, err
		}
		number := curation.SearchPassage(d, query)
		p := d.Passages[number-1]
		snippet, _, _ := strings.Cut(p.Text, "\n")
		snippet = snippet[:min(len(snippet), s.limit/leads)]
		for !utf8.ValidString(snippet) {
			snippet = snippet[:len(snippet)-1]
		}
		if !page.add(struct {
			URL     string                 `json:"url"`
			Title   string                 `json:"title"`
			Snippet string                 `json:"snippet"`
			Corpus  artifact.ID            `json:"corpus"`
			Source  dataset.PassageLocator `json:"source"`
		}{url, d.Title, snippet, s.corpus, a.Locate(number, p)}) {
			break
		}
	}
	return page.result()
}

var errResearchLimit = errors.New("research: one result exceeds the available context")

// Account for escaped JSON and delimiters. Never return part of a locator,
// word or encoded frame.
type researchPage struct {
	limit int
	data  []byte
}

func (p *researchPage) add(row any) bool {
	b, err := json.Marshal(row)
	if err != nil || len(b)+len(p.data)+2 > p.limit {
		if len(p.data) == 0 {
			p.limit = 0
		}
		return false
	}
	if len(p.data) == 0 {
		p.data = append(p.data, '[')
	} else {
		p.data = append(p.data, ',')
	}
	p.data = append(p.data, b...)
	return true
}

func (p *researchPage) result() (json.RawMessage, error) {
	if p.limit < 2 {
		return nil, errResearchLimit
	}
	if len(p.data) == 0 {
		return json.RawMessage("[]"), nil
	}
	return append(p.data, ']'), nil
}

// Parse a closed set of document selectors. No stage is a process, a URL
// fetch, a filesystem path or input to a command interpreter.
func browse(command string) (string, func(int, string) bool, error) {
	invalid := errors.New("webterminal: use browse URL with an optional head, sed, rg or grep filter")
	if !strings.HasPrefix(command, "browse ") || strings.ContainsAny(command, "\x00\r\n") {
		return "", nil, invalid
	}
	url, filter, pipe := strings.Cut(command[len("browse "):], " | ")
	first, last := 1, math.MaxInt
	if pipe {
		switch {
		case strings.HasPrefix(filter, "head -n "):
			n, err := strconv.Atoi(strings.TrimPrefix(filter, "head -n "))
			if err != nil || n <= 0 {
				return "", nil, errors.Join(invalid, err)
			}
			last = n
		case strings.HasPrefix(filter, "sed -n '") && strings.HasSuffix(filter, "p'"):
			left, right, _ := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(filter, "sed -n '"), "p'"), ",")
			a, errA := strconv.Atoi(left)
			b, errB := strconv.Atoi(right)
			if errA != nil || errB != nil || a <= 0 || b < a {
				return "", nil, errors.Join(invalid, errA, errB)
			}
			first, last = a, b
		case strings.HasPrefix(filter, "rg ") || strings.HasPrefix(filter, "grep "):
			flags, pattern, ok := strings.Cut(filter, "'")
			if !ok || !strings.HasSuffix(pattern, "'") || strings.Count(pattern, "'") != 1 {
				return "", nil, invalid
			}
			fold := false
			for _, flag := range strings.Fields(flags)[1:] {
				switch flag {
				case "-n":
				case "-i", "-ni", "-in":
					fold = true
				default:
					return "", nil, invalid
				}
			}
			if fold {
				pattern = strings.ToLower(pattern)
			}
			terms := strings.Split(strings.TrimSuffix(pattern, "'"), "|")
			if slices.Contains(terms, "") {
				return "", nil, invalid
			}
			return url, func(_ int, line string) bool {
				if fold {
					line = strings.ToLower(line)
				}
				return slices.ContainsFunc(terms, func(term string) bool { return strings.Contains(line, term) })
			}, nil
		default:
			return "", nil, invalid
		}
	}
	return url, func(i int, _ string) bool { return i >= first && i <= last }, nil
}

// SearchStore can see grants changed by another publisher and distinguish
// released bytes from a retained artifact identity.
type SearchStore interface {
	artifact.Reader
	artifact.ContentPresence
	Refresh(context.Context) error
}

type researchCalls struct{ used atomic.Int64 }

func (c *researchCalls) take(limit int) error {
	if c.used.Add(1) > int64(limit) {
		return errors.New("research: call budget exhausted")
	}
	return nil
}

type searchTurn struct {
	datasets []artifact.ID
	calls    researchCalls
}

type searchTurnKey struct{}

// WithAgentDatasets binds one turn to a named agent's active datasets.
func WithAgentDatasets(ctx context.Context, ids []artifact.ID) context.Context {
	return context.WithValue(ctx, searchTurnKey{}, &searchTurn{datasets: ids})
}

// A search description is usable only for its exact grant. Even a cached
// index needs both its corpus and its postings to remain in the store.
func requireSearch(ctx context.Context, store SearchStore, m Manual) error {
	g := m.Research
	if g == nil {
		return ErrManualUnregistered
	}
	if turn, ok := ctx.Value(searchTurnKey{}).(*searchTurn); ok && !slices.Contains(turn.datasets, g.Corpus) {
		return errors.New("search: corpus outside the active agent's datasets")
	}
	expected, err := g.bind(searchDeclaration())
	if err != nil || expected.ID != m.ID {
		return errors.Join(ErrManualUnregistered, err)
	}
	ids := []artifact.ID{g.Corpus, g.Index}
	present, err := store.PresentContents(ctx, ids)
	if err != nil {
		return err
	}
	if len(present) != len(ids) {
		return ErrManualUnregistered
	}
	return nil
}

// RegisterSearch gives Chat and MCP the same local query operation. Recheck
// the manual after waiting for the index, even when it is already open.
// A Chat turn shares its call budget. Stateless MCP requests each ask once.
func RegisterSearch(e *Executor, store SearchStore) (GrantedBuiltin, error) {
	var current *researchSession
	var id artifact.ID
	entry := make(chan struct{}, 1)
	search := func(ctx context.Context, manual Manual, raw json.RawMessage) (json.RawMessage, error) {
		select {
		case entry <- struct{}{}:
			defer func() { <-entry }()
		case <-ctx.Done():
			return nil, context.Cause(ctx)
		}
		active, err := ResolveRegisteredManual(ctx, store, "search")
		if err != nil || active.Research == nil || active.ID != manual.ID {
			return nil, errors.Join(errors.New("search: inactive or stale manual"), err)
		}
		if turn, ok := ctx.Value(searchTurnKey{}).(*searchTurn); ok {
			if err := turn.calls.take(active.Research.Calls); err != nil {
				return nil, err
			}
		}
		if id != active.ID {
			opened, err := active.Research.open(ctx, store)
			if err != nil {
				return nil, err
			}
			current, id = opened, active.ID
		}
		return current.read(ctx, active.Name, raw)
	}
	if err := e.registerGranted("search", search); err != nil {
		return nil, err
	}
	return search, nil
}
