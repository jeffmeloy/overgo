//go:build modeltest

package audioparity

import (
	"cmp"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode"

	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
)

// TestListenOnManualAMI measures the unprompted timed-word path before any
// research rubric uses it. Only evaluation sees the human words and identities.
func TestListenOnManualAMI(t *testing.T) {
	t.Parallel()
	corpus := loadSpeakerCorpus(t)
	root := filepath.Dir(corpus.path)
	verifySpeakerModel(t, filepath.Join(root, "model"))
	fixture := loadCTCTrainingFixture(t)
	_, commit := snapshotAudioSource(t)
	store := testcheck.Must(overgodb.Create(newPrivateDataRoot(t).Store))(t)
	defer store.Close()
	publication := audioPublication{store: store}
	corpus, annotations := verifySpeakerCorpus(t, corpus, &publication)
	alignment, _, _ := publication.publishAlignment(t, fixture)
	speaker, _ := publishSpeaker(t, &publication, filepath.Join(root, "model"))
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "go-host"))(t)
	batch, err := environment.Batch("listen/environment")
	publication.commit(t, batch, err)
	var policy dataset.AudioInspectionPolicy
	readAudioFixtureJSON(t, "../dataset/testdata/audio_inspection_policy.json", &policy)
	session := testcheck.Must(speechrecognition.LoadSession(t.Context(), store, alignment.ID, adapterAcceptanceMemory))(t)
	defer session.Close()
	var totals listenErrors
	for _, clip := range corpus.Clips {
		name := filepath.Base(clip.File)
		data := testcheck.Must(os.ReadFile(filepath.Join(root, name)))(t)
		policy.MaximumEncodedBytes = uint64(len(data))
		policy.MaximumSamples = clip.End - clip.Start
		request := speechactivity.AlignmentRequest{Span: recipecontract.SampleSpan{End: policy.MaximumSamples},
			Timing: speechactivity.WordTiming{WindowSamples: int(policy.MaximumSamples), Diarization: speaker.ID}}
		lease := testcheck.Must(session.Lease(t.Context()))(t)
		_, run, err := lease.Align(t.Context(), data, dataset.AudioPayloadOrigin{Container: alignmentFileID(t, clip.SHA256)}, policy, request,
			recipecontract.SpeechRunBinding{Key: "listen/run/" + name, CodeCommit: commit, Environment: environment.ID})
		testcheck.NoError(t, lease.Release())
		testcheck.NoError(t, err)
		report, _, err := speechactivity.ReadTimedWords(t.Context(), store, run)
		testcheck.NoError(t, err)
		if report.TextSource != "heard" || run.Recipe != alignment.ID || run.CodeCommit != commit || run.Environment != environment.ID {
			t.Fatal("timing was conditioned or run binding differs")
		}
		heard := testcheck.Must(speechactivity.RequireHeardWords(t.Context(), store, run.ID, alignmentFileID(t, clip.SHA256), policy.MaximumSamples))(t)
		turns := testcheck.Must(speechrecognition.RequireSpeechTurns(t.Context(), store, report.Speakers))(t)
		score := testcheck.Must(evaluation.ScoreSpeechTurns(t.Context(), clip.manualTurns(report.Source), turns, request.Span, adapterAcceptanceMemory))(t)
		var reference []speechactivity.AttributedWord
		for _, name := range []string{"A", "B", "C", "D"} {
			for _, word := range manualSpeakerWords(t, annotations, clip, name) {
				reference = append(reference, speechactivity.AttributedWord{Word: word, Speakers: []string{name}})
			}
		}
		slices.SortStableFunc(reference, func(a, b speechactivity.AttributedWord) int {
			return cmp.Compare(a.Word.Span.Start, b.Word.Span.Start)
		})
		if len(reference) == 0 {
			t.Fatal("no manual words")
		}
		mapping := make(map[string]string)
		for _, m := range score.Mapping {
			mapping[m.Predicted] = m.Reference
		}
		totals.compare(reference, heard, mapping)
		totals.ReferenceSamples += score.ReferenceSpeakerSamples
		totals.Missed += score.MissedSpeakerSamples
		totals.FalseAlarm += score.FalseAlarmSpeakerSamples
		totals.Confused += score.ConfusedSpeakerSamples
		t.Logf("%s manual=%d heard=%d speaker-time=%d DER=%g", name, len(reference), len(heard), score.ReferenceSpeakerSamples, score.DiarizationErrorRate)
	}
	fmt.Printf("AMI EN2002b %d clips %+v DER=%g\n", corpus.Selected, totals, float64(totals.Missed+totals.FalseAlarm+totals.Confused)/float64(totals.ReferenceSamples))
	if totals.Matched == 0 || totals.Matched+totals.Deleted+totals.Substituted != totals.Manual || totals.Matched+totals.Inserted+totals.Substituted != totals.Heard {
		t.Fatal("no matched timing evidence or incomplete word accounting")
	}
	fmt.Printf("HONESTY mean absolute endpoint error %.2f ms and unique speaker errors %d/%d on exact matches only. Full words within each clip. AMI training overlap, no held-out or singing claim.\n",
		float64(totals.EndpointSamples)/(2*16*float64(totals.Matched)), totals.SpeakerErrors, totals.Matched)
}

type listenErrors struct {
	Manual, Heard, Matched, Deleted, Inserted, Substituted, SpeakerErrors int
	EndpointSamples, ReferenceSamples, Missed, FalseAlarm, Confused       uint64
}

// Trace a minimum word edit path on these short clips. Prefer diagonals,
// then deletions on ties. Neither time nor speaker breaks a text tie.
func (e *listenErrors) compare(manual, heard []speechactivity.AttributedWord, mapping map[string]string) {
	normalize := func(words []speechactivity.AttributedWord) []string {
		text := make([]string, len(words))
		for i, w := range words {
			text[i] = strings.Map(func(r rune) rune {
				if unicode.IsPunct(r) {
					return -1
				}
				return unicode.ToLower(r)
			}, w.Word.Text)
		}
		return text
	}
	a, b := normalize(manual), normalize(heard)
	e.Manual += len(a)
	e.Heard += len(b)
	dist := make([][]int, len(a)+1)
	for i := range dist {
		dist[i] = make([]int, len(b)+1)
		for j := range dist[i] {
			switch {
			case i == 0 || j == 0:
				dist[i][j] = i + j
			case a[i-1] != "" && a[i-1] == b[j-1]:
				dist[i][j] = dist[i-1][j-1]
			default:
				dist[i][j] = 1 + min(dist[i-1][j], dist[i][j-1], dist[i-1][j-1])
			}
		}
	}
	for i, j := len(a), len(b); i > 0 || j > 0; {
		switch {
		case i > 0 && j > 0 && a[i-1] != "" && a[i-1] == b[j-1]:
			i--
			j--
			e.Matched++
			want, got := manual[i].Word.Span, heard[j].Word.Span
			e.EndpointSamples += max(want.Start, got.Start) - min(want.Start, got.Start) + max(want.End, got.End) - min(want.End, got.End)
			if len(heard[j].Speakers) != 1 || mapping[heard[j].Speakers[0]] != manual[i].Speakers[0] {
				e.SpeakerErrors++
			}
		case i > 0 && j > 0 && dist[i][j] == 1+dist[i-1][j-1]:
			e.Substituted++
			i--
			j--
		case i > 0 && dist[i][j] == 1+dist[i-1][j]:
			e.Deleted++
			i--
		default:
			e.Inserted++
			j--
		}
	}
}
