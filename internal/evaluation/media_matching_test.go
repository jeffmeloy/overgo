package evaluation

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// offeredTexts are the texts a matching question lists behind each letter, one map a listing in the order listed.
func offeredTexts(question string) []map[string]string {
	var listings []map[string]string
	for line := range strings.SplitSeq(question, "\n") {
		letter, text, listed := strings.Cut(line, ". ")
		if !listed || len(letter) != 1 {
			continue
		}
		if letter == "A" {
			listings = append(listings, map[string]string{})
		}
		listings[len(listings)-1][letter] = text
	}
	return listings
}

// TestMediaMatchingAnswersNameEachMediumsOwnText holds each suite to its construction: every letter of an answer is
// the one before the text of the medium it answers for, in the order the prompt names the media; the picture suite asks
// about the clip suite's clips with its options and answers; no medium is asked about twice in a suite; and each right
// answer is asked for as often as another.
func TestMediaMatchingAnswersNameEachMediumsOwnText(t *testing.T) {
	t.Parallel()
	spec := captionFixture(t, 4, 6)
	spec.Cases = 4
	recordings := make([]SpokenRecording, MatchingMedia(spec.Cases))
	said := map[string]string{}
	for index := range recordings {
		recordings[index] = SpokenRecording{Name: fmt.Sprintf("spoken-%d", index), Text: fmt.Sprintf("WORDS %d", index)}
		said[recordings[index].Name+recordingExtension] = recordings[index].Text
	}
	suites := testcheck.Must(BuildMediaMatching(spec, recordings))(t)
	clips := testcheck.Must(BuildCaptionMatching(spec))(t)
	// text is what a medium's own text is: a frame's clip's caption, a recording's words.
	text := func(medium NamedMedia) string {
		if medium.Kind == MediaAudio {
			return said[medium.Name]
		}
		return "caption of " + strings.TrimSuffix(medium.Name, imageExtension)
	}
	for _, test := range []struct {
		suite GeneratedAnswerSuite
		kinds []MediaKind
		// listing is which of the question's listings answers for each medium.
		listing []int
		answers map[string]int
	}{
		{suites.Image, []MediaKind{MediaImage}, []int{0}, nil},
		{suites.Images, []MediaKind{MediaImage, MediaImage}, []int{0, 0}, map[string]int{"AB": 2, "BA": 2}},
		{suites.Mixed, []MediaKind{MediaImage, MediaAudio}, []int{0, 1}, map[string]int{"AA": 1, "AB": 1, "BA": 1, "BB": 1}},
	} {
		if _, err := CompileGeneratedAnswer(test.suite); err != nil || len(test.suite.Cases) != spec.Cases {
			t.Fatalf("%s has %d cases, compiled: %v", test.suite.Source, len(test.suite.Cases), err)
		}
		asked, answers := map[string]bool{}, map[string]int{}
		for _, testCase := range test.suite.Cases {
			media, question := ParseMediaPrompts(testCase.Prompt)
			listings, answer := offeredTexts(question), testCase.Answers[0]
			if len(media) != len(test.kinds) || len(answer) != len(media) {
				t.Fatalf("%s names %v and answers %q, want %v", testCase.Name, media, answer, test.kinds)
			}
			answers[answer]++
			if want := []string{"AB", "A B", "A, B"}; answer == "AB" && !slices.Equal(testCase.Answers, want) {
				t.Errorf("%s takes %q for a right answer, want %q", testCase.Name, testCase.Answers, want)
			}
			for place, medium := range media {
				if medium.Kind != test.kinds[place] || listings[test.listing[place]][answer[place:place+1]] != text(medium) {
					t.Errorf("%s answers %q for %v, whose text is %q among %v", testCase.Name, answer, medium, text(medium), listings)
				}
				if asked[medium.Name] {
					t.Errorf("%s asks about %s again", testCase.Name, medium.Name)
				}
				asked[medium.Name] = true
			}
		}
		if test.answers != nil && fmt.Sprint(answers) != fmt.Sprint(test.answers) {
			t.Errorf("%s answers %v, want %v", test.suite.Source, answers, test.answers)
		}
	}
	for index, picture := range suites.Image.Cases {
		_, clip, clipQuestion, _ := ParseMediaPrompt(clips.Cases[index].Prompt)
		_, frame, frameQuestion, _ := ParseMediaPrompt(picture.Prompt)
		if strings.TrimSuffix(frame, imageExtension) != strings.TrimSuffix(clip, clipExtension) || !slices.Equal(picture.Answers, clips.Cases[index].Answers) ||
			fmt.Sprint(offeredTexts(frameQuestion)) != fmt.Sprint(offeredTexts(clipQuestion)) {
			t.Errorf("the picture suite's case %d is not the clip suite's", index)
		}
	}
	repeated := slices.Clone(recordings)
	repeated[1].Text = repeated[0].Text
	for name, wrong := range map[string][]SpokenRecording{"a recording short": recordings[1:], "one text offered twice": repeated} {
		if _, err := BuildMediaMatching(spec, wrong); err == nil {
			t.Errorf("%s was built", name)
		}
	}
}

// TestACaseOfSeveralMediaBindsEachInOrder holds a prompt of several media to their order and their question, and the
// compiled case to both media's own references: the same two shown the other way round are another case.
func TestACaseOfSeveralMediaBindsEachInOrder(t *testing.T) {
	t.Parallel()
	const question = "Which matches?\nAnswer AB or BA."
	shown := []NamedMedia{{MediaImage, "one.png"}, {MediaAudio, "two.flac"}, {MediaImage, "three.png"}}
	if media, asked := ParseMediaPrompts(mediaPrompts(shown, question)); !slices.Equal(media, shown) || asked != question {
		t.Fatalf("read back %v asking %q", media, asked)
	}
	if media, asked := ParseMediaPrompts(question); len(media) != 0 || asked != question {
		t.Fatalf("a question naming no media read as %v asking %q", media, asked)
	}
	if mediaPrompts(shown[:1], question) != mediaPrompt(MediaImage, "one.png", question) {
		t.Fatal("a prompt of one medium is not the prompt it always was")
	}
	input := func(format string) MediaInput {
		return MediaInput{Content: planID(t, artifact.KindFile, format), Decode: MediaDecode{Format: format},
			Runtime: MediaRuntime{Model: planID(t, artifact.KindModel, "asked"), Recipe: planID(t, artifact.KindRecipe, "asked recipe")}}
	}
	for _, kind := range []MediaKind{MediaImage, MediaAudio, MediaVideo} {
		for _, format := range []string{"image", "audio"} {
			if held := input(format); !held.valid() || held.reads(kind) != (string(kind) == format) {
				t.Errorf("a %s input reads as a %s: %t, valid %t", format, kind, held.reads(kind), held.valid())
			}
		}
	}
	sampled := input("audio")
	sampled.Decode.Frames = 8
	if sampled.valid() {
		t.Error("a recording that samples frames was admitted")
	}
	environment, runtime := planEnvironment(t, "several media"), &namedMediaRuntime{input: input}
	campaign := testcheck.Must(NewCampaign(overgodbtest.Open(t, t.TempDir()), runtime, modelrecipe.ProgramIdentity{
		Model:      planID(t, artifact.KindModel, "asked"),
		Definition: planID(t, artifact.KindModelDefinition, "asked definition"),
		Recipe:     planID(t, artifact.KindRecipe, "asked recipe"),
	}, environment, planTestCommit))(t)
	document := func(media ...NamedMedia) []byte {
		suite := GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: "fixture", Source: "fixture",
			Cases: []GeneratedAnswerCase{{Name: "one", Prompt: mediaPrompts(media, question), MaxTokens: matchingPairTokens, Answers: []string{"AB"}}}}
		return testcheck.Must(json.Marshal(suite))(t)
	}
	compile := func(media ...NamedMedia) CompiledSuite {
		return testcheck.Must(campaign.CompileSuite(t.Context(), document(media...)))(t)
	}
	compiled := compile(shown...)
	bound, rest := ParseMediaPrompts(compiled.firstAsked(t))
	if rest != question || len(bound) != len(shown) {
		t.Fatalf("the case asks %q of %v, want %q of %d media", rest, bound, question, len(shown))
	}
	for place, medium := range bound {
		want := testcheck.Must(namedInput(input, shown[place]).Reference())(t)
		if medium != (NamedMedia{shown[place].Kind, want}) {
			t.Errorf("medium %d is asked as %v, want %s %s", place, medium, shown[place].Kind, want)
		}
	}
	turned, moved := slices.Clone(shown), slices.Clone(shown)
	slices.Reverse(turned)
	for place := range moved {
		moved[place].Name = movedPrefix + moved[place].Name
	}
	if compile(turned...).plan.Identity() == compiled.plan.Identity() {
		t.Error("the same media shown the other way round are the same cases")
	}
	if compile(moved...).plan.Identity() != compiled.plan.Identity() {
		t.Error("the same media under other file names are other cases")
	}
	runtime.input = func(string) MediaInput { return input("image") }
	if _, err := campaign.CompileSuite(t.Context(), document(shown...)); err == nil {
		t.Error("a recording resolved as a picture was bound")
	}
}

// movedPrefix begins the name of a file that holds what the file of the rest of its name does.
const movedPrefix = "moved-"

// namedInput is the input a medium named resolves to: content of its own under the format its kind is decoded by.
func namedInput(input func(format string) MediaInput, medium NamedMedia) MediaInput {
	held := input(string(medium.Kind))
	held.Content, _ = artifact.IdentifyBytes(artifact.KindFile, []byte(strings.TrimPrefix(medium.Name, movedPrefix)))
	return held
}

// namedMediaRuntime resolves each medium to content of its own name.
type namedMediaRuntime struct {
	observedRuntime
	input func(format string) MediaInput
}

func (r *namedMediaRuntime) ResolveMedia(_ context.Context, kind MediaKind, name string) (MediaInput, error) {
	return namedInput(r.input, NamedMedia{kind, name}), nil
}

// firstAsked is the first case's prompt as the compiled suite asks it.
func (suite CompiledSuite) firstAsked(t *testing.T) string {
	t.Helper()
	for _, content := range suite.plan.authorities {
		var bound GeneratedAnswerSuite
		if content.Descriptor.ID == suite.plan.body.CaseProfile && json.Unmarshal(content.Data, &bound) == nil {
			return bound.Cases[0].Prompt
		}
	}
	t.Fatal("the compiled suite binds no case profile")
	return ""
}
