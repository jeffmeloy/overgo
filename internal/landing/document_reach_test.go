package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestATestOnlyDocumentInvalidatesOnlyItsReaders. Package server holds two browser tests that run its
// code, and, under the cycle's tags, TestResource, which reads fixtures/e4b/audio.wav by name, TestVoice, which reads
// the manifest naming voice.wav through a helper, and TestTone, which reads fixtures/walked/tone.wav, a file package
// walk's test may read by a name the census cannot follow, so its readers are not proven. Package clip reads clip.wav
// into a variable its package's tests share as they initialize, which says no one test reads it.
const (
	documentServer       = "package server\n\n// Serve serves.\nfunc Serve() string { return \"page\" }\n"
	documentBrowser      = "package server\n\nimport \"testing\"\n\nfunc TestWebUIBrowserPage(t *testing.T) { _ = Serve() }\n\nfunc TestWebUIBrowserForm(t *testing.T) { _ = Serve() }\n"
	documentResourceTest = "//go:build modeltest\n\npackage server\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n" +
		"func TestResource(t *testing.T) { _, _ = os.ReadFile(\"../../fixtures/e4b/audio.wav\") }\n\n" +
		"func readVoice(t *testing.T) { _, _ = os.ReadFile(\"../../fixtures/e4b/manifest.json\") }\n\n" +
		"func TestVoice(t *testing.T) { readVoice(t) }\n\n" +
		"func TestTone(t *testing.T) { _, _ = os.ReadFile(\"../../fixtures/walked/tone.wav\") }\n"
	documentWalkTest = "package walk\n\nimport (\n\t\"io/fs\"\n\t\"path/filepath\"\n\t\"testing\"\n)\n\n" +
		"func TestWalk(t *testing.T) {\n\tfor _, name := range []string{\"tones\"} {\n" +
		"\t\t_ = filepath.WalkDir(filepath.Join(\"..\", \"..\", \"fixtures\", \"walked\", name), func(string, fs.DirEntry, error) error { return nil })\n\t}\n}\n"
	documentClip     = "package clip\n\n// Clip clips.\nfunc Clip() string { return \"clip\" }\n"
	documentClipTest = "package clip\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nvar clip, _ = os.ReadFile(\"../../fixtures/e4b/clip.wav\")\n\n" +
		"func TestClip(t *testing.T) { _, _ = clip, Clip() }\n\nfunc TestOther(t *testing.T) { _ = Clip() }\n"
)

// TestATestOnlyDocumentInvalidatesOnlyItsReaders holds the one rule over records (CurrentTestsAt) to what a change to a
// document only tests read reaches (SQA-822): the tests whose declarations spell it, or a manifest it is read through,
// and those that name such a declaration, never the other tests of their package. 2548b56f0 changed
// fixtures/e4b_protocol/audio.wav, which one modeltest file of internal/server read, and the webui lane ran all 165 of
// internal/server's browser tests, which read nothing of it, for 1m21s. So a change to audio.wav owes TestResource alone;
// to voice.wav, which the manifest names, or to the manifest, TestVoice alone, through its helper; to audio.wav deleted,
// TestResource, which still names it. A file beneath no package whose readers the census cannot prove, as audio.wav
// was, is judged by its readers' tests alike, not by their packages' reach: tone.wav owes TestTone alone. Where a test
// variable of the package reads it as the package's tests initialize, no one test can be told, and every test of clip
// is owed.
func TestATestOnlyDocumentInvalidatesOnlyItsReaders(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", "fixtures/e4b/audio.wav": "RIFF audio\n", "fixtures/e4b/voice.wav": "RIFF voice\n",
		"README.md":                  "checkout\n",
		"skill.md":                   "see docs/sqa.md\n",
		"docs/sqa.md":                "review process\n",
		"fixtures/e4b/manifest.json": `{"voice":"voice.wav","model_dir":"models/speech","model_files":[{"name":"README.md","bytes":17}]}`,
		"fixtures/e4b/clip.wav":      "RIFF clip\n", "fixtures/walked/tone.wav": "RIFF tone\n",
		"internal/walk/walk_test.go": documentWalkTest,
		"internal/server/server.go":  documentServer, "internal/server/browser_test.go": documentBrowser,
		"internal/server/resource_model_test.go": documentResourceTest,
		"fixtures/e4b/production.json":           "{}",
		"fixtures/e4b/shared.json":               "{}",
		"fixtures/e4b/mixed.json":                "{}",
		"fixtures/e4b/startup.json":              "{}",
		"fixtures/e4b/production-manifest.json":  `{"input":"production.json"}`,
		"internal/server/reader.go": `package server
import "os"
const shared = "fixtures/e4b/shared.json"
type Loader struct{}
func Record(data []byte) error { return os.WriteFile(shared, data, 0600) }
func (Loader) Load() { _, _ = os.ReadFile("fixtures/e4b/production-manifest.json") }
func Palette() { _, _ = os.ReadFile(shared); _, _ = os.ReadFile("fixtures/e4b/mixed.json") }
`,
		"internal/server/reader_test.go": `package server
import ("testing"; "os")
func TestLoad(t *testing.T) { Loader{}.Load(); _, _ = os.ReadFile("../../fixtures/e4b/mixed.json") }
func TestPalette(t *testing.T) { Palette() }
func TestDocs(t *testing.T) { _, _ = os.ReadFile("../../skill.md") }
`,
		"internal/clip/startup.go": `package clip
import "os"
const name = "fixtures/e4b/startup.json"
var startup, _ = os.ReadFile(name)
func Record(data []byte) error { return os.WriteFile(name, data, 0600) }
`,
		"internal/clip/clip.go": documentClip, "internal/clip/clip_test.go": documentClipTest,
	})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	digest, machine := testcheck.Must(plan.CurrentDataDigest())(t), plan.MachineIdentity()
	// executed are the tests by package directory, each with the functions its pass executed.
	executed := map[string]map[string][]string{
		"internal/server": {"TestWebUIBrowserPage": {"internal/server/server.go Serve"}, "TestWebUIBrowserForm": {"internal/server/server.go Serve"},
			"TestDocs":     {"internal/server/server.go Serve"},
			"TestResource": {"internal/server/server.go Serve"}, "TestVoice": {"internal/server/server.go Serve"}, "TestTone": {"internal/server/server.go Serve"},
			"TestLoad": {"internal/server/reader.go Loader.Load"}, "TestPalette": {"internal/server/reader.go Palette"}},
		"internal/clip": {"TestClip": {"internal/clip/clip.go Clip"}, "TestOther": {"internal/clip/clip.go Clip"}},
	}
	key := func(directory, test string) string { return plan.PassedTest("fixture/"+directory, test) }
	for directory, tests := range executed {
		for test, functions := range tests {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key(directory, test): {Commit: base, Lane: "models", DataDigest: digest, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key(directory, test): {Functions: functions, Commit: base, Machine: machine}}))
		}
	}
	for _, row := range []struct {
		name    string
		edits   map[string]string
		deleted []string
		owed    []string
	}{
		{name: "nothing"},
		{name: "production method through a manifest", edits: map[string]string{"fixtures/e4b/production.json": "{ }"}, owed: []string{"TestLoad"}},
		{name: "production constant shared with writer", edits: map[string]string{"fixtures/e4b/shared.json": "{ }"}, owed: []string{"TestPalette"}},
		{name: "test and production readers", edits: map[string]string{"fixtures/e4b/mixed.json": "{ }"}, owed: []string{"TestLoad", "TestPalette"}},
		{name: "production startup", edits: map[string]string{"fixtures/e4b/startup.json": "{ }"}, owed: []string{"TestClip", "TestOther"}},
		{name: "checkout file with the name of an external model file", edits: map[string]string{"README.md": "amended checkout\n"}},
		{name: "link followed by a test", edits: map[string]string{"docs/sqa.md": "amended process\n"}, owed: []string{"TestDocs"}},
		{name: "audio.wav", edits: map[string]string{"fixtures/e4b/audio.wav": "RIFF audio again\n"}, owed: []string{"TestResource"}},
		{name: "voice.wav, through the manifest", edits: map[string]string{"fixtures/e4b/voice.wav": "RIFF voice again\n"}, owed: []string{"TestVoice"}},
		{name: "the manifest", edits: map[string]string{"fixtures/e4b/manifest.json": "{\"voice\": \"voice.wav\", \"rate\": 16000}\n"}, owed: []string{"TestVoice"}},
		{name: "audio.wav deleted", deleted: []string{"fixtures/e4b/audio.wav"}, owed: []string{"TestResource"}},
		{name: "tone.wav, whose readers are not proven", edits: map[string]string{"fixtures/walked/tone.wav": "RIFF tone again\n"}, owed: []string{"TestTone"}},
		{name: "clip.wav, read as the package initializes", edits: map[string]string{"fixtures/e4b/clip.wav": "RIFF clip again\n"}, owed: []string{"TestClip", "TestOther"}},
	} {
		t.Run(row.name, func(t *testing.T) {
			t.Cleanup(func() {
				git("checkout", "-q", "--", ".")
			})
			for _, path := range slices.Sorted(maps.Keys(row.edits)) {
				testcheck.WriteTextFile(t, root, path, row.edits[path])
			}
			for _, path := range row.deleted {
				testcheck.NoError(t, os.Remove(filepath.Join(root, filepath.FromSlash(path))))
			}
			current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
			var owed []string
			for directory, tests := range executed {
				for test := range tests {
					if !current("models", "./"+directory, key(directory, test)) {
						owed = append(owed, test)
					}
				}
			}
			if slices.Sort(owed); !slices.Equal(owed, row.owed) {
				t.Errorf("the re-test owes %v; want %v", owed, row.owed)
			}
		})
	}
}

// TestReaderCensusKeepsItsSource checks that a later lookup of a removed
// document sees the same code that established the original reader set.
func TestReaderCensusKeepsItsSource(t *testing.T) {
	t.Parallel()
	const file = "internal/p/p.go"
	f := newRepoFixture(t, map[string]string{file: documentServer, "cmd/tool/main.go": "package main\nfunc main() {}\n"})
	readers := checkoutCensus(f.repo)
	// A removed script outside the census has no document readers to
	// look up. The same suffix under testdata is a measured fixture.
	calls := 0
	var count census = func() (*documentCensus, error) {
		calls++
		return readers()
	}
	if _, known, err := count.possible("scripts/removed.sh"); err != nil || known || calls != 0 {
		t.Fatalf("non-document triggered %d census lookups, known=%t err=%v", calls, known, err)
	}
	if _, known, err := count.possible("internal/p/testdata/removed.sh"); err != nil || !known {
		t.Fatalf("missing fixture reader analysis, known=%t err=%v", known, err)
	}
	taken := testcheck.Must(readers())(t)
	f.write(file, "package server\n")
	snapshot := testcheck.Must(taken.source())(t)
	for _, source := range snapshot.Files {
		if source.Path == file {
			if string(source.Data) != documentServer {
				t.Error("a census lookup reloaded the edited file")
			}
			return
		}
	}
	t.Fatal("the reader was absent from the census")
}
