package bookstudio

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"net/url"
	"reflect"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/strictjson"
)

// Operation is one thing that a person or a program does with films. The server answers it under its name, and offers it
// to agents as a tool.
type Operation struct {
	Name  string
	Says  string
	Reads bool           // whether it leaves everything as it is
	Asks  map[string]any // the JSON schema of what it is asked with
	do    func(ctx context.Context, st *Studio, asked []byte) (any, error)
}

// Do answers what was asked, as a JSON object.
func (o Operation) Do(ctx context.Context, st *Studio, asked []byte) (any, error) {
	return o.do(ctx, st, asked)
}

// Asked is what an operation is asked with, as JSON, from the texts that an address or a command line has. A name that the
// operation does not have stays, so that Do refuses it, and so does a text that is no JSON where more than a text can be.
func (o Operation) Asked(given url.Values) ([]byte, error) {
	asked := map[string]any{}
	for name, texts := range given {
		var kind any
		if field := find(o.Fields(), func(f *Field) bool { return f.Name == name }); field != nil {
			kind = cmp.Or(field.Shape["type"], "anything")
		}
		last := texts[len(texts)-1]
		switch {
		case kind == "array":
			asked[name] = texts
		case kind != nil && kind != "string" && json.Valid([]byte(last)):
			asked[name] = json.RawMessage(last)
		default:
			asked[name] = last
		}
	}
	return json.Marshal(asked)
}

// Fields are what the operation is asked with, in the order its schema lists them.
func (o Operation) Fields() []Field { return o.Asks["properties"].(inOrder) }

func operation[T any](name, says string, reads bool, do func(context.Context, *Studio, T) (any, error)) Operation {
	return Operation{Name: name, Says: says, Reads: reads, Asks: shapeOf(reflect.TypeFor[T](), "", map[string][]string{"stages": stages, "modes": modes}, nil),
		do: func(ctx context.Context, st *Studio, raw []byte) (any, error) {
			var asked T
			if err := strictjson.DecodeBytes(raw, &asked); err != nil {
				return nil, err
			}
			return do(ctx, st, asked)
		}}
}

type (
	askNothing struct{}
	askStop    struct {
		Film string `json:"film"`
		Job  string `json:"job" says:"The job shown by progress or film.run. A replacement run cannot be stopped by this request."`
	}
	askHistory struct {
		Film     string `json:"film"`
		Revision int    `json:"revision,omitzero" says:"The revision reviewed before changing history."`
		Redo     bool   `json:"redo,omitzero" says:"Reapply the last change taken back."`
	}
	askPart struct {
		Faults    bool        `json:"faults,omitzero" says:"Group saved take findings by opening size, transition, cast count and reference picture count."`
		SoundCues *cueRequest `json:"sound_cues,omitzero" says:"Suggest cutaways from the original sound of one recording hold, without editing it."`
		Turns     bool        `json:"turns,omitzero" says:"Suggest anonymous speaker turns in unassigned recording intervals from saved analysis."`
		Choice    *takeChoice `json:"choice,omitzero" says:"Preview the effects of keeping a movie take without changing the project."`
		Film      string      `json:"film"`
		At        []string    `json:"at,omitzero" says:"The names that lead to one part of it, as in edit, when only that is wanted."`
	}
	askCreate struct {
		Title      string     `json:"title"`
		Idea       *storyIdea `json:"idea,omitzero" says:"Open a movie with your own first shot, without a book or writing model."`
		Production Production `json:"production,omitzero" says:"Defaults to a movie."`
		Book       string     `json:"book,omitzero" says:"The text to make the film of, with a line like Chapter 2 or # The river before each chapter."`
		Script     *Script    `json:"script,omitzero" says:"A finished script, when there is no book."`
		Look       Look       `json:"look,omitzero" says:"One of the looks that films lists, or your own."`
		Notes      string     `json:"notes,omitzero" says:"What the director wants, above every rule of the model that writes."`
		Shots      int        `json:"shots,omitzero" says:"About how many shots the film has, as many as the book needs without it."`
		Models     Models     `json:"models,omitzero" says:"What the film is made with: the model being served, and the recipes that /generation/capabilities lists."`
		Retakes    int        `json:"retakes,omitzero" says:"How many more times a shot is drawn while a check finds something in all its takes."`
		Titles     bool       `json:"titles,omitzero" says:"Whether the film and its chapters open with their titles."`
	}
	askRewrite struct {
		Film  string     `json:"film"`
		Shot  string     `json:"shot"`
		Wish  string     `json:"wish,omitzero" says:"What the writing model should change in the shot."`
		Story *storyPlan `json:"story,omitzero" says:"Preview a directed shot without calling the writer. Return the same plan with its review key to apply."`
	}
	askMake struct {
		Extend   *extension     `json:"extend,omitzero" says:"Start a shot from imported footage or extend a saved take."`
		Revision int            `json:"revision,omitzero" says:"The revision reviewed before starting a film or shot."`
		Branch   *takeBranch    `json:"branch,omitzero" says:"Make a variation from one saved movie take without changing the chosen take."`
		Output   *OutputRequest `json:"output,omitzero" says:"Render approved takes at the reviewed revision."`
		Film     string         `json:"film"`
		Shot     string         `json:"shot,omitzero" says:"The only shot to make."`
		Until    string         `json:"until,omitzero" one:"stages" says:"The last stage to make, to look at the result before the next."`
		Preview  int            `json:"preview,omitzero" says:"For an avatar project, the revision reviewed. Make only the selected portrait (pictures), audition (lines), or take with the accepted audio (shots)."`
	}
	askProgress struct {
		Film  string `json:"film"`
		After int    `json:"after,omitzero" says:"How many lines of the run are known. The answer comes once there are more."`
	}
)

// Listed is a film among the others.
type Listed struct {
	ID      string  `json:"id"`
	Title   string  `json:"title"`
	Shots   int     `json:"shots"`
	Seconds float64 `json:"seconds,omitzero"` // of the finished film
	Running bool    `json:"running,omitzero"`
}

// Listing is every film, with what a person chooses from for one.
type Listing struct {
	Films   []Listed            `json:"films"`
	Looks   []Look              `json:"looks"`
	Choices map[string][]string `json:"choices"` // the values that some fields have, by what they are
}

// choices are the values of the fields that have a few.
func choices() map[string][]string {
	return map[string][]string{
		"modes": modes, "stages": stages, "opens": {InTake, ByCut, ByDissolve, ByFade}, "heard": keys(effectsNow()),
		"sizes": keys(framingSizes), "sides": keys(framingSides),
	}
}

// Saved is a film after a change.
type Saved struct {
	Film     string `json:"film"`
	Revision int    `json:"revision"`
}

type portraitChoice struct {
	File  artifact.ID `json:"file,omitzero"`
	Waits string      `json:"waits,omitzero"`
}

// State is a film with what follows from it.
type State struct {
	order         []Segment
	SequenceError string           `json:"sequence_error,omitzero"`
	Extension     *extensionGrid   `json:"extension,omitzero"`
	Render        *RenderResources `json:"render,omitzero"`
	Output        *OutputTimeline  `json:"output,omitzero"`
	Screens       []Screen         `json:"screens,omitzero"`
	Film
	Recorded  []RecordedShot            `json:"recorded,omitzero"`
	Preview   *PresenterPreview         `json:"preview,omitzero"`
	Portraits map[string]portraitChoice `json:"portraits,omitzero"`
	Needs     []Step                    `json:"needs"` // what is missing, in the order it is made
	Found     []Finding                 `json:"found"` // what the review of its script says
	Shown     map[string]Shown          `json:"shown"` // by shot
	Run       Progress                  `json:"run"`   // with the last line of the newest run
	Lines     []ReadingLine             `json:"lines,omitzero"`
}

// Shown is what the film has of a shot.
type Shown struct {
	Take     int         `json:"take,omitzero"` // one-based, including when two requests returned the same clip
	Restart  string      `json:"restart,omitzero"`
	Next     string      `json:"next,omitzero"`
	Clip     artifact.ID `json:"clip,omitzero"`     // of the take it shows
	Waits    string      `json:"waits,omitzero"`    // why it has none, or not all that is heard with it
	Prompt   string      `json:"prompt,omitzero"`   // what H3 is told
	Pictures []string    `json:"pictures,omitzero"` // the keys of those that are sent with it
}

// State reads a film with what follows from it.
func (st *Studio) State(ctx context.Context, id string) (*State, error) {
	film, err := st.Film(ctx, id)
	if err != nil {
		return nil, err
	}
	now := State{Film: *film, Shown: map[string]Shown{}}
	if now.Pending != nil && now.Pending.Revision+1 != now.Revision {
		// A later edit needs fresh bounds and approval before rendering.
		now.Pending = nil
	}
	defer func() {
		if err := now.arrange(); err != nil {
			now.SequenceError = err.Error()
		}
		now.applyPictures()
		if now.Production.Mode == movie && len(now.Shown) != 0 {
			now.Output = now.outputTimeline()
		}
	}()
	now.Run, _ = st.progress(id, 0)
	now.Run.Said = now.Run.Said[max(0, len(now.Run.Said)-1):]
	defer film.listing()()
	if len(film.Production.Presenters) > 0 {
		now.Portraits = make(map[string]portraitChoice, len(film.Production.Presenters))
		for i := range film.Production.Presenters {
			p := &film.Production.Presenters[i]
			id, err := film.readyPortrait(p)
			if err != nil {
				now.Portraits[p.ID] = portraitChoice{Waits: err.Error()}
			} else {
				now.Portraits[p.ID] = portraitChoice{File: id}
			}
		}
	}
	if film.Production.Mode == followAudio {
		now.Recorded, now.Needs, err = film.recorded()
	} else {
		now.Needs, err = film.Steps("")
	}
	if err != nil {
		return nil, err
	}
	if st.Resources != nil {
		work := now.Run.work
		if !now.Run.Running {
			if next := find(now.Needs, func(s *Step) bool { return s.Waits == "" }); next != nil {
				work = next.renderWork()
			}
		}
		room := st.Resources(ctx, work)
		now.Render = &room
	}
	if film.Production.Mode != movie {
		now.Preview, err = film.presenterPreview()
		if err == nil && film.Production.Mode == readScript {
			now.Lines, err = film.readingLines()
		}
		now.readerScreens()
		now.Output = now.outputTimeline()
		now.rehearsalScreens()
		return &now, err
	}
	now.Found = film.Review()
	grid := shotLengths()
	now.Extension = &grid
	if film.Book.Valid() && len(film.Script.Scenes) > 0 && !slices.ContainsFunc(now.Needs, func(step Step) bool { return step.Stage == Writing }) {
		source, err := artifact.RequireTypedContent(ctx, st.Store, film.Book)
		if err != nil {
			return nil, err
		}
		book, err := ReadBook(string(source.Data))
		if err != nil {
			now.Found = append(now.Found, Finding{Code: "book_unreadable", Detail: err.Error(), Fix: "Check the book text and chapter headings."})
		} else {
			now.Found = append(now.Found, film.Script.reviewBook(book)...)
		}
	}
	for i := range film.Script.Scenes {
		scene := &film.Script.Scenes[i]
		for n := range scene.Shots {
			var shown Shown
			brief, err := film.Script.Brief(scene, n)
			if err != nil {
				shown.Waits = err.Error()
			}
			shown.Prompt = brief.Prompt
			for _, picture := range brief.Pictures {
				shown.Pictures = append(shown.Pictures, picture.key())
			}
			placed, waits := film.placed(scene, n)
			if waits != nil {
				shown.Waits = waits.Error()
			}
			shown.Clip = placed.clip
			if take := placed.take; take != nil {
				takes := film.Takes[scene.Shots[n].ID]
				for i := range takes {
					if take == &takes[i] {
						shown.Take = i + 1
						break
					}
				}
				shown.Restart = st.restartReason(ctx, film, take)
				if scene.hasEnding(n+1, take.Clip) {
					shown.Next = scene.Shots[n+1].ID
				}
			}
			now.Found = append(now.Found, placed.review()...)
			now.Shown[scene.Shots[n].ID] = shown
			if placed.clip.Valid() && placed.runs > 0 {
				now.movieScreen(scene, placed)
			}
		}
	}
	return &now, nil
}

func saved(film *Film, err error) (any, error) {
	if err != nil {
		return nil, err
	}
	return Saved{Film: film.ID, Revision: film.Revision}, nil
}

// Operations are everything that is done with films.
var Operations = sync.OnceValue(func() []Operation {
	return []Operation{
		operation("films", "Lists the films, and the looks a new one can have.", true, func(ctx context.Context, st *Studio, _ askNothing) (any, error) {
			ids, err := st.Films(ctx)
			if err != nil {
				return nil, err
			}
			listing := Listing{Films: []Listed{}, Looks: looksNow(), Choices: choices()}
			for _, id := range ids {
				film, err := st.Film(ctx, id)
				if err != nil {
					return nil, err
				}
				now, _ := st.progress(id, 0)
				listed := Listed{ID: id, Title: film.Script.Title, Running: now.Running}
				for _, scene := range film.Script.Scenes {
					listed.Shots += len(scene.Shots)
				}
				if film.Cut != nil {
					listed.Seconds = film.Cut.Seconds
				}
				listing.Films = append(listing.Films, listed)
			}
			return listing, nil
		}),
		operation("film", "Reads a film: its script, what was made for it, what it still needs, and what the review of the script found.", true, func(ctx context.Context, st *Studio, asked askPart) (any, error) {
			if asked.Faults {
				if asked.SoundCues != nil || asked.Turns || asked.Choice != nil || len(asked.At) > 0 {
					return nil, errors.New("request take findings separately")
				}
				film, err := st.Film(ctx, asked.Film)
				if err != nil {
					return nil, err
				}
				return film.takeReport(), nil
			}
			if asked.SoundCues != nil && (asked.Turns || asked.Choice != nil || len(asked.At) != 0) {
				return nil, errors.New("request sound cues separately")
			}
			if asked.Turns || asked.Choice != nil {
				if len(asked.At) != 0 || asked.Turns && asked.Choice != nil {
					return nil, errors.New("request a film field, turn suggestions or a take preview separately")
				}
				f, err := st.Film(ctx, asked.Film)
				if err != nil {
					return nil, err
				}
				if asked.Turns {
					return st.suggestTurns(ctx, f)
				}
				return f.takeImpact(*asked.Choice)
			}
			now, err := st.State(ctx, asked.Film)
			if err == nil && asked.SoundCues != nil {
				return st.soundCues(ctx, now, *asked.SoundCues)
			}
			if err != nil || len(asked.At) == 0 {
				return now, err
			}
			whole, err := asJSON(now)
			if err != nil {
				return nil, err
			}
			return found(whole, asked.At), nil
		}),
		operation("create", "Starts a movie or avatar project from text or stored media. Nothing is made yet.", false, func(ctx context.Context, st *Studio, asked askCreate) (any, error) {
			film := Film{Production: asked.Production, Shots: asked.Shots, Models: asked.Models, Retakes: asked.Retakes, Titles: asked.Titles}
			if asked.Script != nil {
				film.Script = *asked.Script
			}
			if idea := asked.Idea; idea != nil {
				if asked.Script != nil || asked.Book != "" || strings.TrimSpace(idea.Action) == "" ||
					cmp.Or(film.Production.Mode, movie) != movie {
					return nil, errors.New("describe the opening shot of a new movie without a book or script")
				}
				film.Script = idea.script()
			}
			film.Script.Title = cmp.Or(asked.Title, film.Script.Title)
			film.Script.Notes = cmp.Or(asked.Notes, film.Script.Notes)
			film.Script.Look = cmp.Or(asked.Look, film.Script.Look)
			return saved(st.Create(ctx, film, asked.Book))
		}),
		operation("finish-still", "Save a separate PNG from a picture using Lanczos, RTX or Kandinsky ImageSR. Keep the source and settings.", false, func(ctx context.Context, st *Studio, asked askStillFinish) (any, error) {
			return st.finishStill(ctx, asked)
		}),
		operation("finish-clip", "Preview a silent frame range or export a separate RTX or Kandinsky VSR MP4 with original audio and subtitles.", false, func(ctx context.Context, st *Studio, asked media.ClipEnhancement) (any, error) {
			return st.finishClip(ctx, asked)
		}),
		operation("alternate", "Fits a garment, transfers a character performance, edits an object or background, or previews an aligned take through the saved mask, keeping the original soundtrack.", false, func(ctx context.Context, st *Studio, asked askAlternate) (any, error) {
			return st.alternate(ctx, asked)
		}),
		operation("edit", "Changes one part of a film: a shot, a look, a model, the take that is kept, a picture, a recording or a clip of your own. It is refused when the part is no longer what it was. What depends on it is made again by the next run.", false, func(ctx context.Context, st *Studio, asked Edit) (any, error) {
			return saved(st.Edit(ctx, asked))
		}),
		operation("undo", "Takes back or redoes the last change of a film. What was made for the film since then stays.", false, func(ctx context.Context, st *Studio, asked askHistory) (any, error) {
			return saved(st.history(ctx, asked))
		}),
		operation("rewrite", "Direct a shot with a preview, or ask the film's writing model to change one shot.", false, func(ctx context.Context, st *Studio, asked askRewrite) (any, error) {
			if asked.Story != nil {
				return st.directStory(ctx, asked)
			}
			return saved(st.Rewrite(ctx, asked.Film, asked.Shot, asked.Wish))
		}),
		operation("make", "Starts to make what a film needs, in the background. Ask progress how it goes.", false, func(ctx context.Context, st *Studio, asked askMake) (any, error) {
			var err error
			if asked.Extend != nil {
				err = st.startExtension(ctx, asked)
			} else if asked.Branch != nil {
				err = st.startBranch(ctx, asked)
			} else if asked.Output != nil {
				err = st.startOutput(ctx, asked)
			} else if asked.Preview != 0 {
				err = st.startPreview(ctx, asked)
			} else {
				err = st.startFilm(ctx, asked)
			}
			if err != nil {
				return nil, err
			}
			now, _ := st.progress(asked.Film, 0)
			return now, nil
		}),
		operation("progress", "Waits for news of a film's newest run: what it made, and at the end what it could not make and why.", true, func(ctx context.Context, st *Studio, asked askProgress) (any, error) {
			return st.Progress(ctx, asked.Film, asked.After)
		}),
		operation("stop", "Stops a film's run. What it made stays, and the next run goes on from there.", false, func(ctx context.Context, st *Studio, asked askStop) (any, error) {
			film, err := st.Film(ctx, asked.Film)
			if err == nil {
				err = st.Stop(asked.Film, asked.Job)
			}
			return saved(film, err)
		}),
	}
})

// OperationNamed is the operation with that name.
func OperationNamed(name string) (Operation, error) {
	names := make([]string, 0, len(Operations()))
	for _, each := range Operations() {
		if each.Name == name {
			return each, nil
		}
		names = append(names, each.Name)
	}
	return Operation{}, errors.New("BookStudio does one of: " + strings.Join(names, ", "))
}

// The Model Context Protocol, by which agents call tools: JSON-RPC messages, of which these are answered.
type (
	rpcRequest struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      json.RawMessage `json:"id"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params"`
	}
	rpcAnswer struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      json.RawMessage `json:"id"`
		Result  any             `json:"result,omitzero"`
		Error   *rpcError       `json:"error,omitzero"`
	}
	rpcError struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	}
	rpcTool struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		InputSchema map[string]any  `json:"inputSchema"`
		Annotations map[string]bool `json:"annotations"`
	}
	rpcText struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	rpcCalled struct {
		Content []rpcText `json:"content"`
		IsError bool      `json:"isError"`
	}
)

// Codes that JSON-RPC gives its errors.
const (
	rpcNotJSON   = -32700
	rpcNoMethod  = -32601
	rpcBadParams = -32602
)

// RPC answers one message of an agent, with nil for one that wants no answer.
func (st *Studio) RPC(ctx context.Context, message []byte) any {
	var asked rpcRequest
	if err := json.Unmarshal(message, &asked); err != nil {
		return rpcAnswer{JSONRPC: "2.0", ID: json.RawMessage("null"), Error: &rpcError{Code: rpcNotJSON, Message: err.Error()}}
	}
	if len(asked.ID) == 0 {
		return nil
	}
	result, failed := st.rpc(ctx, asked)
	return rpcAnswer{JSONRPC: "2.0", ID: asked.ID, Result: result, Error: failed}
}

func (st *Studio) rpc(ctx context.Context, asked rpcRequest) (any, *rpcError) {
	switch asked.Method {
	case "initialize":
		var hello struct {
			Version string `json:"protocolVersion"`
		}
		if err := json.Unmarshal(asked.Params, &hello); err != nil {
			return nil, &rpcError{Code: rpcBadParams, Message: err.Error()}
		}
		// Every version so far has these few messages, so the one the agent speaks is taken.
		return map[string]any{"protocolVersion": hello.Version, "capabilities": map[string]any{"tools": map[string]any{}},
			"serverInfo": map[string]string{"name": "bookstudio", "version": "14"}}, nil
	case "ping":
		return map[string]any{}, nil
	case "tools/list":
		var tools []rpcTool
		for _, each := range Operations() {
			tools = append(tools, rpcTool{Name: each.Name, Description: each.Says, InputSchema: each.Asks, Annotations: map[string]bool{"readOnlyHint": each.Reads}})
		}
		return map[string]any{"tools": tools}, nil
	case "tools/call":
		var call struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(asked.Params, &call); err != nil {
			return nil, &rpcError{Code: rpcBadParams, Message: err.Error()}
		}
		tool, err := OperationNamed(call.Name)
		if err != nil {
			return nil, &rpcError{Code: rpcBadParams, Message: err.Error()}
		}
		if len(call.Arguments) == 0 {
			call.Arguments = json.RawMessage("{}")
		}
		answer, err := tool.Do(ctx, st, call.Arguments)
		var said []byte
		if err == nil {
			said, err = json.Marshal(answer)
		}
		if err != nil {
			said = []byte(err.Error())
		}
		return rpcCalled{Content: []rpcText{{Type: "text", Text: string(said)}}, IsError: err != nil}, nil
	}
	return nil, &rpcError{Code: rpcNoMethod, Message: "no method " + asked.Method}
}
