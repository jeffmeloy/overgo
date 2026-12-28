//go:build modeltest

package audioparity

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
)

func TestSpeechAlignmentAcceptance(t *testing.T) {
	t.Parallel()
	fixture := loadCTCTrainingFixture(t)
	source := loadAlignmentFixture(t)
	sourceDirectory, commit := snapshotAudioSource(t)
	roots := newPrivateDataRoot(t)
	storePath := roots.Store
	store, err := overgodb.Create(storePath)
	testcheck.NoError(t, err)
	defer store.Close()
	publication := audioPublication{store: store}
	definition, base, profile := publication.publishAlignment(t, fixture)
	transform, err := trainingdata.NewTextTransform(true)
	testcheck.NoError(t, err)
	content, err := transform.Content()
	testcheck.NoError(t, err)
	shard, annotations := alignmentFileID(t, source.ShardSHA256), alignmentFileID(t, source.AnnotationSHA256)
	publication.commit(t, artifact.Batch{Key: "alignment/sources", Contents: []artifact.Content{content}, Artifacts: []artifact.Descriptor{
		{ID: shard, Size: source.ShardBytes}, {ID: annotations, Size: source.AnnotationBytes},
	}}, nil)
	environment, err := runrecord.CurrentEnvironment("cpu", "go-host")
	testcheck.NoError(t, err)
	batch, err := environment.Batch("alignment/environment")
	publication.commit(t, batch, err)
	policyData, err := os.ReadFile("../dataset/testdata/audio_inspection_policy.json")
	testcheck.NoError(t, err)
	var policy dataset.AudioInspectionPolicy
	testcheck.NoError(t, json.Unmarshal(policyData, &policy))
	for _, test := range source.Cases {
		policy.MaximumSamples = max(policy.MaximumSamples, test.Samples)
		policy.MaximumEncodedBytes = max(policy.MaximumEncodedBytes, test.EncodedBytes)
	}
	rows, err := dataset.OpenParquetRows(t.Context(), source.path, []string{"audio.bytes", "audio_id", "text"}, adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	defer rows.Close()
	session, err := speechrecognition.LoadSession(t.Context(), store, definition.ID, adapterAcceptanceMemory)
	testcheck.NoError(t, err)
	defer session.Close()
	completed, words, boundaries := 0, 0, 0
	var commandInputs []map[string]any
	var expectedScores []evaluation.AlignmentScore
	for _, test := range source.Cases {
		t.Run(test.ID, func(t *testing.T) {
			row, err := rows.Read(t.Context(), test.Row)
			if err != nil || row["audio.bytes"] == nil || row["audio_id"] == nil || *row["audio_id"] != test.ID || row["text"] == nil || *row["text"] != test.Text {
				t.Fatalf("physical source row: %v", err)
			}
			payload := []byte(*row["audio.bytes"])
			id, err := artifact.IdentifyBytes(artifact.KindFile, payload)
			if err != nil || id.DigestHex() != test.AudioSHA256 || uint64(len(payload)) != test.EncodedBytes {
				t.Fatal("source audio bytes differ")
			}
			origin := dataset.AudioPayloadOrigin{Container: shard, Column: "audio.bytes", Row: &test.Row}
			inspection, err := dataset.InspectAudio(t.Context(), store, payload, origin, policy)
			if err != nil || inspection.Decision.Outcome != recipecontract.AudioAdmissionAccepted || uint64(len(inspection.Samples)) != test.Samples {
				t.Fatalf("source signal admission: %+v %v", inspection.Decision, err)
			}
			target, err := transform.Apply(test.Text)
			testcheck.NoError(t, err)
			transcript := recipecontract.Transcription{Source: inspection.Signal.Source, Text: target, Language: "en"}
			condition, err := artifact.JSONContent(recipecontract.TranscriptionContract(), transcript)
			testcheck.NoError(t, err)
			publication.commit(t, artifact.Batch{Key: "alignment/condition/" + test.ID, Contents: []artifact.Content{condition},
				Lineage: artifact.DependencyLineage(condition.Descriptor.ID, annotations, shard, inspection.Signal.Source.Audio, inspection.Signal.Source.Profile, transform.ID)}, nil)
			request := speechactivity.AlignmentRequest{Transcription: condition.Descriptor.ID, Span: recipecontract.SampleSpan{End: test.Samples}}
			lease, err := session.Lease(t.Context())
			testcheck.NoError(t, err)
			defer lease.Release()
			binding := recipecontract.SpeechRunBinding{Key: "alignment/run/" + test.ID, CodeCommit: commit, Environment: environment.ID}
			predicted, run, err := lease.Align(t.Context(), payload, origin, policy, request, binding)
			testcheck.NoError(t, err)
			if run.Recipe != definition.ID || run.CodeCommit != commit || run.Environment != environment.ID || run.Outcome != runrecord.OutcomeSucceeded || len(run.Outputs) != 1 {
				t.Fatalf("run binding differs: %+v", run)
			}
			persisted, err := speechactivity.RequireAlignment(t.Context(), store, run.Outputs[0])
			if err != nil || !reflect.DeepEqual(persisted, predicted) {
				t.Fatalf("persisted alignment differs: %v", err)
			}
			reference := recipecontract.TimestampedAlignment{Source: transcript.Source, Transcription: condition.Descriptor.ID,
				Items: source.referenceWords(t, test, inspection.Signal.Format.SampleRate, transform)}
			score, err := evaluation.ScoreAlignment(reference, predicted)
			testcheck.NoError(t, err)
			if score.Words == 0 || score.Boundaries != 2*score.Words {
				t.Fatal("incomplete scoring denominator")
			}
			referenceContent, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment/v1"}, reference)
			testcheck.NoError(t, err)
			publication.commit(t, artifact.Batch{Key: "alignment/reference/" + test.ID, Contents: []artifact.Content{referenceContent}, Lineage: artifact.DependencyLineage(referenceContent.Descriptor.ID, condition.Descriptor.ID, annotations, shard)}, nil)
			commandInputs = append(commandInputs, map[string]any{
				"audio":   dataset.AudioPayloadReference{Path: source.path, Audio: id, Origin: origin},
				"request": request, "reference": referenceContent.Descriptor.ID,
			})
			expectedScores = append(expectedScores, score)
			if test.Row == source.Cases[0].Row {
				// A failed invocation cannot contaminate the reusable lease.
				bad := request
				bad.Span.End++
				binding.Key += "/bad-span"
				if _, failed, err := lease.Align(t.Context(), payload, origin, policy, bad, binding); err == nil || failed.Outcome != runrecord.OutcomeFailed {
					t.Fatalf("out-of-source interval did not fail durably: run=%+v error=%v", failed, err)
				}
				binding.Key += "/recovery"
				again, _, err := lease.Align(t.Context(), payload, origin, policy, request, binding)
				if err != nil || !reflect.DeepEqual(again, predicted) {
					t.Fatalf("lease recovery changed output: %v", err)
				}
			}
			rate := float64(inspection.Signal.Format.SampleRate)
			t.Logf("annotation agreement: words=%d boundaries=%d median_ms=%.3f mean_ms=%.3f max_ms=%.3f source=%s output=%s; official forced-alignment-derived timing, not human boundary truth", score.Words, score.Boundaries, score.MedianAbsoluteSamples*1000/rate, score.MeanAbsoluteSamples*1000/rate, float64(score.MaximumAbsoluteSamples)*1000/rate, id, run.Outputs[0])
			completed++
			words += score.Words
			boundaries += score.Boundaries
		})
	}
	if completed != len(source.Cases) || words == 0 || boundaries != words*2 {
		t.Fatalf("alignment coverage: %d/%d clips, %d words %d boundaries", completed, len(source.Cases), words, boundaries)
	}
	testcheck.NoError(t, session.Close())
	testcheck.NoError(t, store.Close())
	manifest, err := json.Marshal(map[string]any{"base_recipe": base.ID, "profile": profile, "memory_bytes": adapterAcceptanceMemory, "inspection": policy, "inputs": commandInputs})
	testcheck.NoError(t, err)
	manifestPath := filepath.Join(t.TempDir(), "alignment.json")
	testcheck.NoError(t, os.WriteFile(manifestPath, manifest, 0o600))
	output := commandInDataRoot(t, sourceDirectory, filepath.Dir(storePath), "go", "run", "./cmd/evaluate", "-alignment-manifest", manifestPath)
	lines := strings.Split(strings.TrimSpace(output), "\n")
	var receipt struct {
		Report         artifact.ID `json:"report"`
		Inputs, Failed int
	}
	if err := json.Unmarshal([]byte(lines[len(lines)-1]), &receipt); err != nil || receipt.Inputs != len(commandInputs) || receipt.Failed != 0 {
		t.Fatalf("native alignment command: %s: %v", output, err)
	}
	reader, err := overgodb.OpenReadOnly(storePath)
	testcheck.NoError(t, err)
	defer reader.Close()
	report, present, err := artifact.ReadContent(t.Context(), reader, receipt.Report)
	if err != nil || !present {
		t.Fatalf("command report absent: %v", err)
	}
	var results []struct {
		Run     artifact.ID               `json:"run"`
		Score   evaluation.AlignmentScore `json:"score"`
		Failure string                    `json:"failure"`
	}
	if err := json.Unmarshal(report.Data, &results); err != nil || len(results) != len(expectedScores) {
		t.Fatalf("command denominator: %v", err)
	}
	for index, result := range results {
		if result.Score != expectedScores[index] || result.Failure != "" {
			t.Fatalf("command/library score differs: %+v", result)
		}
		run, err := runrecord.RequireExactRun(t.Context(), reader, result.Run)
		if err != nil || run.CodeCommit != commit || run.Recipe != definition.ID {
			t.Fatalf("command execution binding: %+v %v", run, err)
		}
	}
	t.Logf("native evaluate command: %d/%d inputs rescored from fresh inference, exact library scores; report=%s", receipt.Inputs-receipt.Failed, receipt.Inputs, receipt.Report)
	testcheck.NoError(t, reader.Close())
	// A caller without annotations can still request timed words. That
	// output is a separate unscored report and cannot replace a score.
	timed := commandInputs[0]["request"].(speechactivity.AlignmentRequest)
	timed.Timing = speechactivity.WordTiming{WindowSamples: int(policy.MaximumSamples)}
	inputs := []map[string]any{{"audio": commandInputs[0]["audio"], "request": timed}}
	manifest = testcheck.Must(json.Marshal(map[string]any{"base_recipe": base.ID, "profile": profile, "memory_bytes": adapterAcceptanceMemory, "inspection": policy, "inputs": inputs, "timing_only": true}))(t)
	testcheck.NoError(t, os.WriteFile(manifestPath, manifest, 0o600))
	output = commandInDataRoot(t, sourceDirectory, filepath.Dir(storePath), "go", "run", "./cmd/evaluate", "-alignment-manifest", manifestPath)
	lines = strings.Split(strings.TrimSpace(output), "\n")
	testcheck.NoError(t, json.Unmarshal([]byte(lines[len(lines)-1]), &receipt))
	check := testcheck.Must(overgodb.OpenReadOnly(storePath))(t)
	defer check.Close()
	doc := testcheck.Must(artifact.RequireTypedContent(t.Context(), check, receipt.Report))(t)
	var timings []struct {
		Run         artifact.ID                `json:"run"`
		Attribution artifact.ID                `json:"attribution"`
		Score       *evaluation.AlignmentScore `json:"score"`
	}
	testcheck.NoError(t, json.Unmarshal(doc.Data, &timings))
	if len(timings) != 1 || timings[0].Score != nil || doc.Descriptor.Schema != "overgo/word-timing-evaluation-report/v1" {
		t.Fatalf("unexpected timing report: %s", doc.Data)
	}
	run := testcheck.Must(runrecord.RequireExactRun(t.Context(), check, timings[0].Run))(t)
	wordsReport, reportID, err := speechactivity.ReadTimedWords(t.Context(), check, run)
	testcheck.NoError(t, err)
	if timings[0].Attribution != reportID || len(wordsReport.Words) != expectedScores[0].Words || wordsReport.TextSource != "stored" {
		t.Fatalf("unexpected timed words: %+v", wordsReport)
	}
	testcheck.NoError(t, check.Close())
	// One invalid interval alongside one valid input must retain both attempts
	// and exit nonzero, without treating the surviving score as a complete pass.
	badRequest := commandInputs[0]["request"].(speechactivity.AlignmentRequest)
	badRequest.Span.End++
	commandInputs[0]["request"] = badRequest
	manifest = testcheck.Must(json.Marshal(map[string]any{"base_recipe": base.ID, "profile": profile, "memory_bytes": adapterAcceptanceMemory, "inspection": policy, "inputs": commandInputs[:2]}))(t)
	testcheck.NoError(t, os.WriteFile(manifestPath, manifest, 0o600))
	refused, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"run", "./cmd/evaluate", "-alignment-manifest", manifestPath},
		Dir: sourceDirectory, Env: dataroot.EnvWith(os.Environ(), filepath.Dir(storePath))})
	if err == nil {
		t.Fatal("partial alignment command reported success")
	}
	found := false
	for line := range strings.SplitSeq(string(refused), "\n") {
		if !strings.HasPrefix(line, "{\"report\":") {
			continue
		}
		if err := json.Unmarshal([]byte(line), &receipt); err != nil || receipt.Inputs != 2 || receipt.Failed != 1 {
			t.Fatalf("partial command denominator: %s %v", refused, err)
		}
		found = true
	}
	if !found {
		t.Fatalf("partial command lost report: %s", refused)
	}
	reader = testcheck.Must(overgodb.OpenReadOnly(storePath))(t)
	defer reader.Close()
	report, present, err = artifact.ReadContent(t.Context(), reader, receipt.Report)
	if err != nil || !present {
		t.Fatalf("partial report absent: %v", err)
	}
	results = nil
	if err := json.Unmarshal(report.Data, &results); err != nil || len(results) != 2 || results[0].Failure == "" || results[1].Failure != "" || results[1].Score != expectedScores[1] {
		t.Fatalf("partial report lost attempts: %s %v", report.Data, err)
	}
	failedRun, err := runrecord.RequireExactRun(t.Context(), reader, results[0].Run)
	if err != nil || failedRun.Outcome != runrecord.OutcomeFailed || len(failedRun.Outputs) != 0 {
		t.Fatalf("partial command failure provenance: %+v %v", failedRun, err)
	}
	t.Log("native evaluator refusal: 1 failed and 1 scored input retained; nonzero exit, no partial pass")
	t.Log(fmt.Sprintf("CPU word alignment: %d/%d real clips, %d words, %d boundaries; separate pinned CTC recurrence oracle; no GPU, human-ground-truth, diarization or production promotion claim", completed, len(source.Cases), words, boundaries))
}

func (publication *audioPublication) publishAlignment(t *testing.T, fixture ctcTrainingFixture) (recipe.Definition, recipe.Definition, speechrecognition.AlignmentProfile) {
	t.Helper()
	base, _ := publication.publishTranscriptionBase(t, fixture)
	profile, err := speechrecognition.NewAlignmentProfile(speechrecognition.AlignmentProfile{
		FrameMapping: "pooled-hop-cells", WordMapping: "whitespace-token-spans", BlankBoundary: "excluded", Confidence: "geometric-mean-target-probability"})
	testcheck.NoError(t, err)
	batch, err := profile.Batch("alignment/profile")
	publication.commit(t, batch, err)
	definition, err := modelrecipe.AlignmentDefinition(base, profile.ID)
	testcheck.NoError(t, err)
	if _, _, err := modelrecipe.PublishCandidate(t.Context(), publication.store, "alignment/recipe", definition); err != nil {
		t.Fatal(err)
	}
	return definition, base, profile
}
