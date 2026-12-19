package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// MediaRuntime names the loaded answering model and its admitted recipes: Projection is the recipe its images reach it
// through, or a candidate composite's bridge adapter, read before any recipe promotes it.
type MediaRuntime struct {
	Model      artifact.ID `json:"model"`
	Recipe     artifact.ID `json:"recipe"`
	Projection artifact.ID `json:"projection,omitzero"`
}

// MediaDecode names the decoder and the frame sampling consumed by a case.
type MediaDecode struct {
	Format string      `json:"format"`
	FPS    float64     `json:"fps,omitzero"`
	Frames int         `json:"frames,omitzero"`
	Tool   artifact.ID `json:"tool,omitzero"`
}

// MediaInput separates consumed bytes from a generated payload's request and producer.
type MediaInput struct {
	Content  artifact.ID  `json:"content,omitzero"`
	Runtime  MediaRuntime `json:"runtime,omitzero"`
	Decode   MediaDecode  `json:"decode"`
	Request  artifact.ID  `json:"request,omitzero"`
	Producer artifact.ID  `json:"producer,omitzero"`
}

// Reference names the bytes and execution that determine an answer.
// A second producer of identical bytes does not require another identical judgment.
func (input MediaInput) Reference() (string, error) {
	input.Request, input.Producer = artifact.ID{}, artifact.ID{}
	id, err := artifact.JSONID(artifact.KindFile, input)
	return id.DigestHex(), err
}

// mediaFormats are the formats that name a medium's own decoder, which samples no frames; a clip's are every other.
var mediaFormats = map[MediaKind]string{MediaImage: "image", MediaAudio: "audio"}

// reads says the input is decoded as a medium of kind is.
func (input MediaInput) reads(kind MediaKind) bool {
	if format, whole := mediaFormats[kind]; whole {
		return input.Decode == MediaDecode{Format: format}
	}
	return kind == MediaVideo && checked.PositiveFinite64(input.Decode.FPS) && input.Decode.Frames > 0 &&
		(input.Decode.Format == "gif" && !input.Decode.Tool.Valid() || input.Decode.Format == "ffmpeg" && input.Decode.Tool.Kind() == artifact.KindFile)
}

func (input MediaInput) valid() bool {
	generated := input.Request.Kind() == artifact.KindFile && input.Producer.Kind() == artifact.KindRun && input.Content.Kind() == artifact.KindOutput
	fixed := !input.Request.Valid() && !input.Producer.Valid() && input.Content.Kind() == artifact.KindFile
	return (generated || fixed) &&
		input.Runtime.Model.Kind() == artifact.KindModel && input.Runtime.Recipe.Kind() == artifact.KindRecipe &&
		(!input.Runtime.Projection.Valid() || input.Runtime.Projection.Kind() == artifact.KindRecipe || input.Runtime.Projection.Kind() == artifact.KindAdapter) &&
		(input.reads(MediaImage) || input.reads(MediaAudio) || input.reads(MediaVideo))
}

type mediaAuthority struct {
	Method artifact.ID  `json:"method"`
	Inputs []MediaInput `json:"inputs"`
}

// CompileSuite resolves media before compilation, comparison or answer lookup.
// Text-only runtimes preserve the ordinary suite compiler.
func (campaign *Campaign) CompileSuite(ctx context.Context, data []byte) (CompiledSuite, error) {
	if campaign == nil || ctx == nil {
		return CompiledSuite{}, errors.New("evaluation: campaign is absent")
	}
	authorities := campaign.Authorities()
	resolver, ok := campaign.runtime.(interface {
		ResolveMedia(context.Context, MediaKind, string) (MediaInput, error)
	})
	if !ok {
		return CompileSuite(data, authorities)
	}
	var document map[string]json.RawMessage
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return CompiledSuite{}, err
	}
	var cases []map[string]json.RawMessage
	if err := json.Unmarshal(document["cases"], &cases); err != nil {
		return CompiledSuite{}, err
	}
	methodCases := make([]map[string]json.RawMessage, len(cases))
	var inputs []MediaInput
	var judged []judgedMedia
	resolved := map[NamedMedia]MediaInput{}
	for index, testCase := range cases {
		if err := ctx.Err(); err != nil {
			return CompiledSuite{}, err
		}
		methodCases[index] = maps.Clone(testCase)
		var prompt string
		if raw, exists := testCase["prompt"]; exists {
			if err := json.Unmarshal(raw, &prompt); err != nil {
				return CompiledSuite{}, err
			}
		}
		named, question := ParseMediaPrompts(prompt)
		if len(named) == 0 {
			continue
		}
		// Each medium a case names is bound by its own reference, in the case as asked and in its method.
		bound, methods := slices.Clone(named), slices.Clone(named)
		for place, medium := range named {
			input, known := resolved[medium]
			if !known {
				var err error
				input, err = resolver.ResolveMedia(ctx, medium.Kind, medium.Name)
				if err != nil {
					return CompiledSuite{}, err
				}
				resolved[medium] = input
			}
			if !input.valid() || !input.reads(medium.Kind) {
				return CompiledSuite{}, errors.New("evaluation: media input authority is incomplete")
			}
			inputs = append(inputs, input)
			reference, err := input.Reference()
			if err != nil {
				return CompiledSuite{}, err
			}
			judged = append(judged, judgedMedia{kind: medium.Kind, name: medium.Name, reference: reference, content: input.Content.DigestHex(), motionKey: motionKey(testCase)})
			method := input
			method.Producer = artifact.ID{}
			if method.Request.Valid() {
				method.Content = artifact.ID{}
			} else {
				method.Runtime = MediaRuntime{}
			}
			methodID, err := artifact.JSONID(artifact.KindProfile, method)
			if err != nil {
				return CompiledSuite{}, err
			}
			bound[place].Name, methods[place].Name = reference, methodID.DigestHex()
			if input.Request.Valid() {
				// The session's admitted judge replaces a suite's descriptive label.
				judge, err := artifact.JSONID(artifact.KindProfile, input.Runtime)
				if err != nil {
					return CompiledSuite{}, err
				}
				document["judge"], err = json.Marshal(judge.String())
				if err != nil {
					return CompiledSuite{}, err
				}
			}
		}
		var err error
		if testCase["prompt"], err = json.Marshal(mediaPrompts(bound, question)); err != nil {
			return CompiledSuite{}, err
		}
		if methodCases[index]["prompt"], err = json.Marshal(mediaPrompts(methods, question)); err != nil {
			return CompiledSuite{}, err
		}
	}
	if len(inputs) == 0 {
		return CompileSuite(data, authorities)
	}
	// How the cases are asked is their method; what an instrument observed of the media is not, so the observations
	// leave the method and are bound to the media the cases judge.
	observed := map[string]json.RawMessage{}
	for _, field := range observationFields {
		if raw, held := document[field]; held {
			observed[field] = raw
			delete(document, field)
		}
	}
	// The cases were decoded from JSON, so they encode.
	document["cases"], _ = json.Marshal(methodCases)
	methodData, err := json.Marshal(document)
	if err != nil {
		return CompiledSuite{}, err
	}
	method, err := CompileSuite(methodData, authorities)
	if err != nil {
		return CompiledSuite{}, err
	}
	authorities.media = &mediaAuthority{Method: method.plan.body.CaseProfile, Inputs: inputs}
	authorities.mediaProfile = method.plan.authorities[0]
	// The cases were decoded from JSON, so they encode.
	document["cases"], _ = json.Marshal(cases)
	if err := bindObservations(document, observed, judged); err != nil {
		return CompiledSuite{}, err
	}
	bound, err := json.Marshal(document)
	if err != nil {
		return CompiledSuite{}, err
	}
	return CompileSuite(bound, authorities)
}

// namesMedia identifies structured media prompts in a retained case profile.
func namesMedia(data []byte) (bool, error) {
	var document struct {
		Cases []struct {
			Prompt string `json:"prompt"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &document); err != nil {
		return false, err
	}
	for _, testCase := range document.Cases {
		if _, _, _, named := ParseMediaPrompt(testCase.Prompt); named {
			return true, nil
		}
	}
	return false, nil
}

// JudgedMedia is what an evaluation record judged: the media inputs its plan bound, each the content it read, the
// request and run that drew it and the runtime that answered it, and the scorer that scored its cases. A record whose
// plan bound no media judged none, and is refused.
func JudgedMedia(ctx context.Context, reader artifact.Reader, record artifact.ID) ([]MediaInput, artifact.ID, error) {
	evaluated, err := runrecord.RequireEvaluation(ctx, reader, record)
	if err != nil {
		return nil, artifact.ID{}, err
	}
	bound, err := runrecord.RequireRun(ctx, reader, evaluated.Run)
	if err != nil {
		return nil, artifact.ID{}, err
	}
	if len(bound.Inputs) == 0 {
		return nil, artifact.ID{}, fmt.Errorf("evaluation: %s's run binds no plan", record)
	}
	plan, err := LoadEvidencePlan(ctx, reader, bound.Inputs[0])
	if err != nil {
		return nil, artifact.ID{}, err
	}
	if plan.body.Media == nil || len(plan.body.Media.Inputs) == 0 {
		return nil, artifact.ID{}, fmt.Errorf("evaluation: %s judged no media", record)
	}
	return plan.body.Media.Inputs, plan.body.Scorer, nil
}
