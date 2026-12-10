package discovery

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheMemoProbesNoWindowsPathItHolds loads a memo whose Windows rows are found on this host by their trailing
// components under the data root's models and checkpoints. A Windows row whose digest and kind a row recorded here
// holds is not looked for, though a copy of its bytes waits at its trailing components; and a row looked for is never
// looked for under its drive, though a file waits at models/C:/...: each LoadMemo had stat'ed about 2,266 such paths,
// 5.6 MB of the record of every memo-reading test's reads (SQA-735). A row held nowhere here is still found.
// Serial: sets OVERGO_DATA_ROOT.
func TestTheMemoProbesNoWindowsPathItHolds(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	kind := artifact.KindTensorSet.String()
	memo := NewMemo()
	remember := func(recorded, file string, payload []byte) {
		info := testcheck.Must(os.Stat(file))(t)
		identity := fileIdentity{id: testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload), size: uint64(len(payload)), present: true}
		memo.record(recorded+"\x00"+kind, info, identity)
	}

	// The held weights, recorded here and on Windows; a copy of them waits where the Windows row's components lead.
	held := []byte("weights recorded on both hosts")
	native := filepath.Join(roots.Models, "held", "weights.bin")
	writeFile(t, native, held)
	remember(native, native, held)
	copied := filepath.Join(roots.Models, "copy", "weights.bin")
	writeFile(t, copied, held)
	testcheck.NoError(t, os.Chtimes(copied, testcheck.Must(os.Stat(native))(t).ModTime(), testcheck.Must(os.Stat(native))(t).ModTime()))
	remember(`C:\Users\person\AppData\Local\Temp\copy\weights.bin`, copied, held)

	// Weights recorded only on Windows: a file waits under the drive's name and one at the components after it.
	fresh := []byte("weights recorded on Windows alone")
	underDrive := filepath.Join(roots.Models, "C:", "Users", "person", "fresh", "weights.bin")
	writeFile(t, underDrive, fresh)
	found := filepath.Join(roots.Checkpoints, "fresh", "weights.bin")
	writeFile(t, found, fresh)
	testcheck.NoError(t, os.Chtimes(found, testcheck.Must(os.Stat(underDrive))(t).ModTime(), testcheck.Must(os.Stat(underDrive))(t).ModTime()))
	remember("C:/Users/person/fresh/weights.bin", underDrive, fresh)
	testcheck.NoError(t, PublishMemo(ctx, store, memo))

	loaded := LoadMemo(ctx, store)
	if _, hit := loaded.lookup(copied+"\x00"+kind, testcheck.Must(os.Stat(copied))(t)); hit {
		t.Errorf("the memo looked for a Windows row whose digest a row of this host holds, and found it at %s", copied)
	}
	for key := range loaded.entries {
		if strings.Contains(key, "/C:/") && filepath.IsAbs(key) {
			t.Errorf("the memo looked for a Windows row under its drive's name, and found it at %s", strings.TrimSuffix(key, "\x00"+kind))
		}
	}
	if _, hit := loaded.lookup(found+"\x00"+kind, testcheck.Must(os.Stat(found))(t)); !hit {
		t.Errorf("the memo did not find the Windows row held nowhere here at %s", found)
	}
	if _, hit := loaded.lookup(native+"\x00"+kind, testcheck.Must(os.Stat(native))(t)); !hit {
		t.Errorf("the memo lost the row recorded here at %s", native)
	}
}
