package evaluation

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

const (
	imageMatchingSource  = "vidgen-1m/image-caption-matching"
	imageMatchingSchema  = "overgo/vidgen-image-caption-matching/v1"
	imagesMatchingSource = "vidgen-1m/multi-image-caption-matching"
	imagesMatchingSchema = "overgo/vidgen-multi-image-caption-matching/v1"
	mixedMatchingSource  = "vidgen-1m+librispeech-test-clean/mixed-matching"
	mixedMatchingSchema  = "overgo/vidgen-librispeech-mixed-matching/v1"

	// matchingPairTokens is the generated length of an answer of two letters: a token each, what parts them and what closes it.
	matchingPairTokens = 4
	recordingExtension = ".flac"

	imageMatchingQuestion  = "Which description matches the image?\n%s\nAnswer with the letter only."
	imagesMatchingQuestion = "Two images are shown. Which description matches each, in the order shown?\n%s\nAnswer with two letters only, the first image's first: AB or BA."
	mixedMatchingQuestion  = "Which description matches the image, and which transcript matches the recording?\nDescriptions of the image:\n%s\nTranscripts of the recording:\n%s\nAnswer with two letters only, the image's first: AA, AB, BA or BB."
)

// SpokenRecording is one recording a mixed case plays: the name it is kept under and the words spoken in it.
type SpokenRecording struct {
	Name string
	Text string
}

// MediaMatchingSuites are the suites a projection is scored on beside its clips' (BuildCaptionMatching), each
// scored apart: one picture among four descriptions, two pictures in order between two, and a picture with a recording,
// each between two.
type MediaMatchingSuites struct {
	Image, Images, Mixed GeneratedAnswerSuite
}

// BuildMediaMatching builds the suites of spec's clips, whose pictures are the clips' middle frames, which the caller cuts.
// The picture suite asks about the clips the clip suite of the same spec asks about, with its descriptions and
// answers. Each case of the other two takes two clips of its own, and a mixed case two recordings of its own, so no
// medium is asked about twice in a suite; the right letters take turns by case.
func BuildMediaMatching(spec CaptionMatchingSpec, recordings []SpokenRecording) (MediaMatchingSuites, error) {
	cases := spec.Cases
	if len(recordings) != MatchingMedia(cases) {
		return MediaMatchingSuites{}, fmt.Errorf("evaluation: %d recordings for %d mixed cases, want two a case", len(recordings), cases)
	}
	spec.Cases = MatchingMedia(cases)
	rounds, captions, err := captionRounds(spec)
	if err != nil {
		return MediaMatchingSuites{}, err
	}
	suite := func(source, schema string) GeneratedAnswerSuite {
		return GeneratedAnswerSuite{Kind: GeneratedAnswerKind, Schema: schema, Source: source, Transforms: []string{TransformTrimSpace, transformLowercase}}
	}
	suites := MediaMatchingSuites{
		Image: suite(imageMatchingSource, imageMatchingSchema), Images: suite(imagesMatchingSource, imagesMatchingSchema), Mixed: suite(mixedMatchingSource, mixedMatchingSchema),
	}
	add := func(to *GeneratedAnswerSuite, vid, question string, answers []string, tokens int, media ...NamedMedia) {
		to.Cases = append(to.Cases, GeneratedAnswerCase{Name: to.Source + "/" + vid, Prompt: mediaPrompts(media, question), MaxTokens: tokens, Answers: answers})
	}
	picture := func(vid string) NamedMedia { return NamedMedia{Kind: MediaImage, Name: vid + imageExtension} }
	for index, round := range rounds[:cases] {
		offered := make([]string, len(round.options))
		for place, option := range round.options {
			offered[place] = captions[option]
		}
		add(&suites.Image, round.vid, fmt.Sprintf(imageMatchingQuestion, lettered(offered)),
			[]string{string(captionLetters[slices.Index(round.options, round.vid)])}, captionAnswerTokens, picture(round.vid))

		shown, other := rounds[2*index].vid, rounds[2*index+1].vid
		played, unplayed := recordings[2*index], recordings[2*index+1]
		if captions[shown] == captions[other] || played.Text == unplayed.Text {
			return MediaMatchingSuites{}, errors.New("evaluation: a matching case offers one text twice")
		}
		// The right one stands first in every second case's descriptions, and in every second pair of cases' transcripts.
		describe, seen := placed(captions[shown], captions[other], index%2 == 1)
		add(&suites.Images, shown, fmt.Sprintf(imagesMatchingQuestion, describe), pairAnswers(seen, string(captionLetters[1-strings.Index(captionLetters, seen)])),
			matchingPairTokens, picture(shown), picture(other))
		transcribe, heard := placed(played.Text, unplayed.Text, index/2%2 == 1)
		add(&suites.Mixed, shown, fmt.Sprintf(mixedMatchingQuestion, describe, transcribe), pairAnswers(seen, heard),
			matchingPairTokens, picture(shown), NamedMedia{Kind: MediaAudio, Name: played.Name + recordingExtension})
	}
	return suites, nil
}

// pairAnswers are the ways a model writes two letters in order: a right pair is right however its letters are parted.
func pairAnswers(first, second string) []string {
	return []string{first + second, first + " " + second, first + ", " + second}
}

// MatchingMedia is how many clips, and how many recordings, the suites of cases draw on: two for each case that offers
// one against another.
func MatchingMedia(cases int) int { return 2 * cases }

// placed lists the right text and the other, the right one second where asked, and is the right one's letter.
func placed(right, other string, second bool) (listing, letter string) {
	if second {
		return lettered([]string{other, right}), string(captionLetters[1])
	}
	return lettered([]string{right, other}), string(captionLetters[0])
}
