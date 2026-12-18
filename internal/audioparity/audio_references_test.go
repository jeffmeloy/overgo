package audioparity

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// overgoMade is the maker a remade capture names in these tests: overgo at a full commit through the remaking command.
var overgoMade = captureProducer{Commit: strings.Repeat("a", 40), Command: SpeechCaptureCommand}

// TestAudioReferencesReadNoStore holds the references the audio acceptances read to the repository and the data root's
// folders, read by name, and never a store (store-pins/audio-references): the transducer captures the second ASR's
// acceptances and its serving consumers read are the records the capture list holds, each valid and of one model, where
// the list had named captures they read from the live store. A remade capture is published with overgo as its maker and
// takes the place of the record it remakes, the others kept; a capture the list does not hold is not remade into it.
func TestAudioReferencesReadNoStore(t *testing.T) {
	t.Parallel()
	var committed []transducerCapture
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join("testdata", "transducer_captures.json"), &committed))
	for _, capture := range committed {
		if err := capture.validate(); err != nil || capture.Model != committed[0].Model {
			t.Errorf("the capture list holds %s, invalid or of another model than %s: %v", capture.Fixture, committed[0].Model, err)
		}
	}

	election := qualificationElection(t)
	roots, store := overgodbtest.DataRoot(t)
	testcheck.Must(artifact.CommitBatch(t.Context(), store, testcheck.Must(election.Batch("speech-capture-test/model"))(t)))(t)
	capture := syntheticTransducerCapture(t, election, strings.Repeat("b", 64))
	capture.Runtime = transducerCapture{}.Runtime
	tensors := &captureTensors{}
	tensors.f32("waveform", []float32{1}, 1)
	path := testcheck.Must(tensors.write(filepath.Join(roots.RoleRoot(dataroot.RoleReferences), "speech-captures", "transducer-synthetic")))(t)
	identity := func(capture transducerCapture) artifact.ID {
		t.Helper()
		return testcheck.Must(artifact.JSONContent(transducerCaptureContract, capture))(t).Descriptor.ID
	}
	replaced, kept := syntheticTransducerCapture(t, election, strings.Repeat("c", 64)), syntheticTransducerCapture(t, election, strings.Repeat("d", 64))
	listPath := filepath.Join(t.TempDir(), "transducer_captures.json")
	testcheck.NoError(t, jsonfile.Write(listPath, []transducerCapture{kept, replaced}, 0o644))
	id := testcheck.Must(recordTransducerCapture(t.Context(), store, capture, overgoMade, path, listPath, identity(replaced)))(t)
	var listed []transducerCapture
	testcheck.NoError(t, jsonfile.DecodeStrict(listPath, &listed))
	if ids := []artifact.ID{identity(listed[0]), identity(listed[len(listed)-1])}; len(listed) != 2 || !slices.Equal(ids, []artifact.ID{identity(kept), id}) {
		t.Errorf("the list holds %d records, %v; want %s kept and the remade %s in place of %s", len(listed), ids, identity(kept), id, identity(replaced))
	}
	if remade := listed[len(listed)-1]; remade.Producer != overgoMade || remade.Runtime.Python != "" || remade.TensorCount != 1 {
		t.Errorf("the remade capture is held made by %+v with Python %q and %d tensors; want overgo alone and 1", remade.Producer, remade.Runtime.Python, remade.TensorCount)
	}
	if _, err := recordTransducerCapture(t.Context(), store, capture, overgoMade, path, listPath, identity(replaced)); err == nil {
		t.Error("a capture the list no longer holds was remade into it")
	}
	remake := SpeechCaptureRemake{Store: store, References: t.TempDir(), Commit: overgoMade.Commit}
	if _, err := RemakeTransducerCapture(t.Context(), remake, listPath, identity(replaced)); err == nil {
		t.Error("a capture the list does not hold was remade before anything was read")
	}
	remake.Commit = overgoMade.Commit[:12]
	if _, err := RemakeTransducerCapture(t.Context(), remake, listPath, id); err == nil {
		t.Error("a remake at an abbreviated commit was admitted")
	}
	if _, err := RemakeEncoderCapture(t.Context(), remake, election, filepath.Join(t.TempDir(), "encoder_capture.json")); err == nil {
		t.Error("an encoder remake at an abbreviated commit was admitted")
	}
}
