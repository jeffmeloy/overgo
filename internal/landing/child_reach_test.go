package landing

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/gomodule"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// The fixture of TestAChildsExecutedCodeOwesItsTest, a module beside this checkout in one workspace, so its code starts
// processes through this checkout's processcontrol: package work's Parent runs in the test's own process, Exited in a
// child of its binary that its TestMain runs and ends by os.Exit, Staged in a child that runs a test of the binary by
// name, Deeper in that child's own child, and Untouched in none; package again starts the children, where the reading
// of what a test spawns does not follow (plan.TestSpawns), each command child with an environment of its own.
const (
	childModule = "overgo/fixture"
	childWork   = "internal/work/work.go"
	childAgain  = "internal/again/again.go"
	childCode   = "package work\n\n// Parent runs in the test's process.\nfunc Parent() int { return 1 }\n\n" +
		"// Exited runs in a child that exits.\nfunc Exited() int { return 2 }\n\n// Staged runs in a child run as a test.\nfunc Staged() int { return 3 }\n\n" +
		"// Deeper runs in a child's child.\nfunc Deeper() int { return 5 }\n\n// Untouched runs nowhere.\nfunc Untouched() int { return 4 }\n"
	childTests = "//go:build cudatest\n\npackage work\n\nimport (\n\t\"os\"\n\t\"syscall\"\n\t\"testing\"\n\n\t\"overgo/fixture/internal/again\"\n)\n\n" +
		"func TestMain(m *testing.M) {\n\tswitch os.Getenv(\"FIXTURE_CHILD\") {\n\tcase \"exit\":\n\t\tos.Exit(Exited() - 2)\n\tcase \"deeper\":\n\t\tos.Exit(Deeper() - 5)\n" +
		"\tcase \"killed\":\n\t\t_ = Exited()\n\t\t_ = syscall.Kill(os.Getpid(), syscall.SIGKILL)\n\t}\n\tos.Exit(m.Run())\n}\n\n" +
		"func TestStartsItself(t *testing.T) {\n\t_ = Parent()\n\tif err := again.Exiting(\"exit\"); err != nil {\n\t\tt.Fatal(err)\n\t}\n" +
		"\tif err := again.Testing(\"^TestStage$\"); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n\n" +
		"func TestStage(t *testing.T) {\n\tif os.Getenv(\"FIXTURE_STAGE\") == \"1\" {\n\t\t_ = Staged()\n\t\tif err := again.Exiting(\"deeper\"); err != nil {\n\t\t\tt.Fatal(err)\n\t\t}\n\t}\n}\n\n" +
		"func TestChildKilled(t *testing.T) {\n\t_ = Parent()\n\t_ = again.Exiting(\"killed\")\n}\n"
	childStarter = "package again\n\nimport (\n\t\"context\"\n\t\"fmt\"\n\t\"os\"\n\n\t\"overgo/internal/processcontrol\"\n)\n\n" +
		"// Exiting runs the binary that runs it again, in an environment of its own that names mode alone.\n" +
		"func Exiting(mode string) error {\n\treturn run(processcontrol.Command{Path: os.Args[0], Env: []string{\"FIXTURE_CHILD=\" + mode}})\n}\n\n" +
		"// Testing runs the binary that runs it again, as the test its pattern names.\n" +
		"func Testing(pattern string) error {\n\treturn run(processcontrol.Command{Path: os.Args[0], Args: []string{\"-test.run=\" + pattern}, Env: append(os.Environ(), \"FIXTURE_STAGE=1\")})\n}\n\n" +
		"func run(command processcontrol.Command) error {\n\treceipt, err := processcontrol.Run(context.Background(), command)\n" +
		"\tif err == nil && receipt.ExitCode != 0 {\n\t\terr = fmt.Errorf(\"the child ended %d\", receipt.ExitCode)\n\t}\n\treturn err\n}\n"
)

// TestAChildsExecutedCodeOwesItsTest holds a lane test's reach to what the processes of the module's code it started
// through processcontrol executed with what it executed itself (SQA-785), each child, named by its parent in the run's
// coverage folder, having written its coverage there: one its TestMain runs and ends by os.Exit, started with an
// environment of its own, one run as a test of the binary by name, and that child's own child, all started through
// another package, which the reading of what a test spawns does not follow. A change to code only a child executed owes
// the test, a change to code none of its processes executed does not, and a test whose child was killed before it wrote
// its coverage is held to its package reach, which every change to its package owes: the children's code had been in no
// profile, and every test that started one had been held to its package reach.
func TestAChildsExecutedCodeOwesItsTest(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	writeModule(t, root, map[string]string{"go.mod": "module " + childModule + "\n\ngo 1.26\n", "go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		childWork: childCode, childAgain: childStarter, "internal/work/work_cuda_test.go": childTests})
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	key := func(test string) string { return plan.PassedTest(childModule+"/internal/work", test) }
	lane := CycleLane{Name: "cuda", Command: []string{"test", "-json", "-count=1"}, Tags: cudaTag}
	scratch := t.TempDir()
	reaches := map[string]plan.ExecutedReach{}
	for _, test := range []string{"TestStartsItself", "TestChildKilled"} {
		ran, err := RunLaneTest(t.Context(), LaneTest{Root: root, Module: childModule, Scratch: scratch, Lane: lane, Package: "./internal/work", Test: test,
			Environment: append(os.Environ(), "GOFLAGS=", "GOWORK="+filepath.Join(root, "go.work"))})
		if err != nil || ran.ReachErr != nil {
			t.Fatalf("%s ended %v, its reach read %v; want it passed and its reach read", test, err, ran.ReachErr)
		}
		ran.Reach.Commit = base
		reaches[key(test)] = ran.Reach
	}
	started := reaches[key("TestStartsItself")]
	for _, function := range []string{"Parent", "Exited", "Staged", "Deeper"} {
		if started.Spawns || !slices.Contains(started.Functions, childWork+" "+function) {
			t.Errorf("the test whose children ran Exited, Staged and Deeper kept %+v; want a reach that names %s", started, function)
		}
	}
	if slices.Contains(started.Functions, childWork+" Untouched") {
		t.Errorf("the test executed %v; want no Untouched", started.Functions)
	}
	if killed := reaches[key("TestChildKilled")]; !killed.Spawns || len(killed.Functions) != 0 {
		t.Errorf("the test whose child was killed kept %+v; want a reach that says it spawns and names no function", killed)
	}
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), reaches))
	results := map[string]plan.TestResult{}
	for test := range reaches {
		results[test] = plan.TestResult{Commit: base, Lane: "cuda", DataDigest: testcheck.Must(plan.CurrentDataDigest())(t), Ended: time.Now()}
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), results))
	for _, row := range []struct {
		name, from, to string
		owed           []string
	}{
		{"code a child that exited executed", "return 2", "return 2 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code a child run as a test executed", "return 3", "return 3 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code a child's child executed", "return 5", "return 5 + 0", []string{"TestChildKilled", "TestStartsItself"}},
		{"code no process executed", "return 4", "return 4 + 0", []string{"TestChildKilled"}},
	} {
		testcheck.WriteTextFile(t, root, childWork, strings.Replace(childCode, row.from, row.to, 1))
		current := testcheck.Must(CurrentTestsAt(t.Context(), root, "", trunkAt(t, root), testcheck.Must(plan.ReadTestResults(trunkAt(t, root)))(t)))(t)
		var owed []string
		for _, test := range []string{"TestChildKilled", "TestStartsItself"} {
			if !current("cuda", "./internal/work", key(test)) {
				owed = append(owed, test)
			}
		}
		if !slices.Equal(owed, row.owed) {
			t.Errorf("a change to %s owes %v; want %v", row.name, owed, row.owed)
		}
	}
}

// TestCoveredChildrenKeepTheDataTheyRead runs a test whose child replaces
// its environment. Only the parent uses the test binary's file log. A program
// the child noted is kept by its digest, and it alone by a test that is
// barred from the data, as a browser test is.
func TestCoveredChildrenKeepTheDataTheyRead(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs("../.."))(t)
	root, data := t.TempDir(), t.TempDir()
	writeModule(t, root, map[string]string{
		"go.mod":  "module " + childModule + "\n\ngo 1.26\n",
		"go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		childWork: childCode,
		"internal/work/work_test.go": `package work
import (
 "os"
 "path/filepath"
 "testing"

 "overgo/internal/artifact"
 "overgo/internal/dataroot"
 "overgo/internal/dataroot/readnotes"
 "overgo/internal/overgodbtest"
 "overgo/internal/processcontrol"
 "overgo/internal/trainingworkflow"
)
func TestData(t *testing.T) {
 base:=os.Getenv(dataroot.Env)
 read:=func(path string){ if _,err:=os.ReadFile(path);err!=nil{ t.Fatal(err) } }
 if mode:=os.Getenv("READ_CHILD");mode!=""{
  _=Deeper()
  _=readnotes.Runtime(os.Getenv("TOOL"))
  roots:=dataroot.ForBase(base)
  if mode=="scratch" {
   live,err:=dataroot.ReadSource(base)
   if err!=nil||live==""{t.Fatal(live,err)}
   roots.Source=live
   for _,loc:=range []artifact.ManagedLocation{
    {Source:true,Role:dataroot.RoleDatasets,Relative:"article one"},
    {Source:true,Role:dataroot.RoleReferences,Relative:"oracle/nested/target"},
    {Source:true,Role:dataroot.RoleModels,Relative:"weights"},
    {Source:true,Role:dataroot.RoleCheckpoints,Relative:"current"},
   }{
    path,err:=loc.Resolve(roots)
    if err!=nil{t.Fatal(err)}
    read(path)
   }
   read(dataroot.ReadPath(filepath.Join(live,"clip-runtimes.json")))
   _=roots.Dataset("private")
   _=roots.References("private")
   _=roots.File(dataroot.TranscriptionPolicy)
   return
  }
  read(dataroot.ReadPath(filepath.Join(base,"models","weights")))
  read(dataroot.ReadPath(filepath.Join(base,"checkpoints","current")))
  read(roots.Dataset("article one"))
  manifest:=roots.Dataset("clips","list")
  name,err:=os.ReadFile(manifest)
  if err!=nil{t.Fatal(err)}
  if _,err:=artifact.IdentifyFile(artifact.KindFile,filepath.Join(filepath.Dir(manifest),string(name)));err!=nil{t.Fatal(err)}
  if _,_,err:=trainingworkflow.PictureManifest(filepath.Join(filepath.Dir(manifest),"pictures"));err!=nil{t.Fatal(err)}
  read(filepath.Join(roots.References("oracle"),"nested","target"))
  read(roots.File(dataroot.ClipRuntimes))
  _=roots.References("candidate")
  notes:=os.Getenv(dataroot.ReadsEnvironment)
  switch mode {
  case "missing": _=os.Remove(notes)
  case "partial": _=os.WriteFile(notes,[]byte(base+"\nreferences/oracle"),0600)
  case "invalid": _=os.WriteFile(notes,[]byte(base+"\ndatasets/../models\n"),0600)
  case "other": _=os.WriteFile(notes,[]byte(t.TempDir()+"\ndatasets/article one\n"),0600)
  }
  return
 }
 _=Parent()
 read(filepath.Join(base,"references","parent"))
 if os.Getenv("MODE")=="scratch"{
  scratch:=overgodbtest.ScratchDataRootDir(t,base)
  _,_=overgodbtest.DataRoot(t)
  base=filepath.Dir(scratch.Store)
 }
 command:=processcontrol.Command{Path:os.Args[0],Args:[]string{"-test.run=^TestData$"},Env:[]string{dataroot.Env+"="+base,"READ_CHILD="+os.Getenv("MODE"),"TOOL="+os.Getenv("TOOL")}}
 if result,err:=processcontrol.Run(t.Context(),command);err!=nil||result.ExitCode!=0{t.Fatal(err,result.ExitCode)}
}
`,
	})
	testcheck.WriteTextFile(t, data, "datasets/clips/list", "indirect.mp4")
	testcheck.WriteTextFile(t, data, "datasets/clips/indirect.mp4", "clip")
	testcheck.WriteTextFile(t, data, "datasets/clips/pictures", "photo.png\ta photo\n")
	testcheck.WriteTextFile(t, data, "datasets/clips/photo.png", "pixels")
	inputs := []string{"datasets/article one", "references/oracle/nested/target", "references/parent", "clip-runtimes.json", "models/weights", "checkpoints/current", "libraries/lib", "runtimes/tool"}
	for _, file := range inputs {
		testcheck.WriteTextFile(t, data, file, "original")
	}
	tool := filepath.Join(t.TempDir(), "ffmpeg")
	testcheck.NoError(t, os.WriteFile(tool, []byte("#!/bin/sh\n"), 0o700))
	test := LaneTest{Root: root, Module: childModule, Scratch: t.TempDir(), Package: "./internal/work", Test: "TestData", Reads: true,
		Lane: CycleLane{Name: "models", Command: []string{"test", "-json", "-count=1"}, Tags: "modeltest"}}
	run := func(mode string, spawns bool) LaneTestRun {
		t.Helper()
		test.Spawns = spawns
		test.Environment = append(os.Environ(), "GOWORK="+filepath.Join(root, "go.work"), "OVERGO_DATA_ROOT="+data, "MODE="+mode, "TOOL="+tool)
		ran, err := RunLaneTest(t.Context(), test)
		if err != nil || ran.ReachErr != nil {
			t.Fatal(mode, err, ran.ReachErr)
		}
		if !spawns && (ran.Reach.Spawns || ran.Reach.Children != 1) {
			t.Fatalf("%s: want one covered child, got %+v", mode, ran.Reach)
		}
		return ran
	}
	ran := run("normal", false)
	if ran.ReadsErr != nil || ran.Reads == nil {
		t.Fatal("covered child held by the entire root", ran.ReadsErr)
	}
	for _, file := range []string{"models/weights", "checkpoints/current"} {
		if _, found := ran.Reads[filepath.Join(data, file)]; !found {
			t.Errorf("missing concrete child read of %s", file)
		}
	}
	if held := ran.Reads[tool]; !strings.HasPrefix(held, "runtime:") {
		t.Errorf("the program the child ran is held by %q, want its runtime digest", held)
	}
	test.Lane.Tags = ""
	if barred := run("normal", false); barred.ReadsErr != nil || len(barred.Reads) != 1 || barred.Reads[tool] != ran.Reads[tool] {
		t.Errorf("a test barred from the data keeps %v (%v), want the program alone", barred.Reads, barred.ReadsErr)
	}
	test.Lane.Tags = "modeltest"
	scratch := run("scratch", false)
	if scratch.ReadsErr != nil || scratch.Reads == nil {
		t.Fatal("private root child held by the entire root", scratch.ReadsErr)
	}
	for _, file := range []string{"datasets", "references", "datasets/private", "references/private", "transcription_policy.json"} {
		if _, found := scratch.Reads[filepath.Join(data, file)]; found {
			t.Errorf("private setup charged to live %s", file)
		}
	}
	for _, file := range inputs[:6] {
		if _, found := scratch.Reads[filepath.Join(data, file)]; !found {
			t.Errorf("child lost live %s", file)
		}
	}
	for _, mode := range []string{"missing", "partial", "invalid", "other", "uncovered"} {
		if other := run(mode, mode == "uncovered"); other.Reads != nil {
			t.Errorf("%s child left partial reads %v", mode, other.Reads)
		}
	}
	for _, file := range []string{"datasets/other", "datasets/clips/other.mp4", "references/other", "models/other", "checkpoints/other"} {
		testcheck.WriteTextFile(t, data, file, "new")
	}
	byReads := plan.TestResult{Reads: ran.Reads}
	bySource := plan.TestResult{Reads: scratch.Reads}
	match := func() func(plan.TestResult) bool {
		return matchingData(func() (string, error) { t.Fatal("unexpected whole digest"); return "", nil }).holds
	}
	if !match()(bySource) {
		t.Error("private root lost credit after unrelated siblings arrived")
	}
	oracle := filepath.Join(data, "references", "oracle")
	listed := plan.TestResult{Reads: map[string]string{oracle: plan.DataReadDigest(oracle)}}
	looked := plan.TestResult{Reads: map[string]string{oracle: plan.LookedDirectory}}
	for _, order := range [][]plan.TestResult{{listed, byReads, looked}, {byReads, looked, listed}} {
		holds := match()
		for _, result := range order {
			if !holds(result) {
				t.Fatalf("unrelated sibling or a different directory read invalidated %v", result.Reads)
			}
		}
	}
	refresh := func(r plan.TestResult) {
		for path, held := range r.Reads {
			r.Reads[path] = plan.HeldReadDigest(path, held)
		}
		if !match()(r) {
			t.Fatal("fresh input stamps did not hold")
		}
	}
	for _, file := range inputs {
		path := filepath.Join(data, file)
		info := testcheck.Must(os.Stat(path))(t)
		testcheck.NoError(t, os.WriteFile(path, []byte("changed input"), 0600))
		if match()(byReads) {
			t.Errorf("kept after %s changed", file)
		}
		if match()(bySource) {
			t.Errorf("private root kept credit after %s changed", file)
		}
		testcheck.NoError(t, os.WriteFile(path, []byte("original"), 0600))
		testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
		if match()(byReads) || match()(bySource) {
			t.Fatalf("restored timestamp revived credit for %s", file)
		}
		refresh(byReads)
		refresh(bySource)
	}
	for _, name := range []string{"indirect.mp4", "photo.png"} {
		path := filepath.Join(data, "datasets", "clips", name)
		info := testcheck.Must(os.Stat(path))(t)
		original := testcheck.Must(os.ReadFile(path))(t)
		testcheck.NoError(t, os.WriteFile(path, []byte("changed media"), 0600))
		if match()(byReads) {
			t.Errorf("kept child credit after changing %s behind a stable manifest", name)
		}
		testcheck.NoError(t, os.Remove(path))
		if match()(byReads) {
			t.Errorf("kept child credit after removing %s", name)
		}
		testcheck.NoError(t, os.WriteFile(path, original, 0600))
		testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
		if match()(byReads) {
			t.Fatalf("restored timestamp revived credit for %s", name)
		}
		refresh(byReads)
	}
	if !match()(bySource) {
		t.Error("private child charged for an unread clip")
	}
	testcheck.NoError(t, os.Mkdir(filepath.Join(data, "references", "candidate"), 0700))
	if match()(byReads) {
		t.Error("kept after a missing candidate appeared")
	}
}

// TestAnAbsentModelProbeIsARead runs a lane test whose covered child asks whether a folder of the data root's models is
// an official Wan layout, and finds it is not (SQA-925). The pass is held by the absent file the probe asked for, so
// the file's coming owes the test again, and a file coming beside it does not. The probe had noted nothing: the pass
// held nothing of the folder, and the checkpoint's arrival left its credit carried.
func TestAnAbsentModelProbeIsARead(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs("../.."))(t)
	root, data := t.TempDir(), t.TempDir()
	writeModule(t, root, map[string]string{
		"go.mod":  "module " + childModule + "\n\ngo 1.26\n",
		"go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		childWork: childCode,
		"internal/work/work_test.go": `package work

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/processcontrol"
)

func TestProbe(t *testing.T) {
	base := os.Getenv(dataroot.Env)
	if os.Getenv("PROBE_CHILD") != "" {
		_ = Deeper()
		official := filepath.Join(base, "models", "wan-official")
		if latentvideo.IsWanOfficial(official) || latentvideo.HasOfficialControl(official) {
			t.Fatal("an empty folder reads as an official Wan layout")
		}
		return
	}
	_ = Parent()
	command := processcontrol.Command{Path: os.Args[0], Args: []string{"-test.run=^TestProbe$"}, Env: []string{dataroot.Env + "=" + base, "PROBE_CHILD=1"}}
	if result, err := processcontrol.Run(t.Context(), command); err != nil || result.ExitCode != 0 {
		t.Fatal(err, result.ExitCode)
	}
}
`,
	})
	testcheck.NoError(t, os.MkdirAll(filepath.Join(data, "models", "wan-official"), 0o755))
	test := LaneTest{Root: root, Module: childModule, Scratch: t.TempDir(), Package: "./internal/work", Test: "TestProbe", Reads: true,
		Lane:        CycleLane{Name: "models", Command: []string{"test", "-json", "-count=1"}, Tags: "modeltest"},
		Environment: append(os.Environ(), "GOWORK="+filepath.Join(root, "go.work"), "OVERGO_DATA_ROOT="+data)}
	ran, err := RunLaneTest(t.Context(), test)
	if err != nil || ran.ReachErr != nil || ran.ReadsErr != nil {
		t.Fatal(err, ran.ReachErr, ran.ReadsErr)
	}
	if ran.Reach.Spawns || ran.Reach.Children != 1 {
		t.Fatalf("want one covered child, got %+v", ran.Reach)
	}
	probed := filepath.Join(data, "models", "wan-official", "vae", "wan_2.1_vae.safetensors")
	if held := ran.Reads[probed]; held != "absent" {
		t.Fatalf("the pass holds the probed %s by %q, want it held absent; its reads are %v", probed, held, ran.Reads)
	}
	holds := func() bool {
		t.Helper()
		return matchingData(func() (string, error) { t.Fatal("unexpected whole digest"); return "", nil }).holds(plan.TestResult{Reads: ran.Reads})
	}
	testcheck.WriteTextFile(t, data, "models/wan-official/README.md", "beside what was probed")
	if !holds() {
		t.Error("a file beside the probed one cost the pass its credit")
	}
	testcheck.WriteTextFile(t, data, "models/wan-official/vae/wan_2.1_vae.safetensors", "the autoencoder")
	if holds() {
		t.Error("the pass kept its credit after the file its probe found absent came to be")
	}
}

// TestAChildlessTestKeepsItsNotedReads runs a lane test that starts no covered child and names a clip of the data root
// through dataroot.ReadPath without opening it, as a test does that hands the path to ffmpeg, which go test's log does
// not see (SQA-927). The pass holds the clip, and loses its credit when the clip changes. The notes of a test with no
// covered child had been dropped whole: 0 of the 32 VidGen clips TestTheScreenSetsACandidateThatLostItsPromptFarther
// decodes were in its pass. What the test opened or looked at itself keeps the stamp its own log gives it, a folder it
// only looked at is not widened to all it holds, and the trees held whole for a child's loader are not held for it.
func TestAChildlessTestKeepsItsNotedReads(t *testing.T) {
	t.Parallel()
	checkout := testcheck.Must(filepath.Abs("../.."))(t)
	root, data := t.TempDir(), t.TempDir()
	writeModule(t, root, map[string]string{
		"go.mod":  "module " + childModule + "\n\ngo 1.26\n",
		"go.work": "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		childWork: childCode,
		"internal/work/work_test.go": `package work

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
)

func TestNotes(t *testing.T) {
	_ = Parent()
	clips := filepath.Join(os.Getenv(dataroot.Env), "datasets", "VidGen")
	// Named for a decoder that is no Go process, and never opened here.
	_ = dataroot.ReadPath(filepath.Join(clips, "handed.mp4"))
	if _, err := os.ReadFile(dataroot.ReadPath(filepath.Join(clips, "opened.mp4"))); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dataroot.ReadPath(clips)); err != nil {
		t.Fatal(err)
	}
}
`,
	})
	for _, file := range []string{"datasets/VidGen/handed.mp4", "datasets/VidGen/opened.mp4", "libraries/lib", "runtimes/tool"} {
		testcheck.WriteTextFile(t, data, file, "original")
	}
	test := LaneTest{Root: root, Module: childModule, Scratch: t.TempDir(), Package: "./internal/work", Test: "TestNotes", Reads: true,
		Lane:        CycleLane{Name: "models", Command: []string{"test", "-json", "-count=1"}, Tags: "modeltest"},
		Environment: append(os.Environ(), "GOWORK="+filepath.Join(root, "go.work"), "OVERGO_DATA_ROOT="+data)}
	ran, err := RunLaneTest(t.Context(), test)
	if err != nil || ran.ReachErr != nil || ran.ReadsErr != nil {
		t.Fatal(err, ran.ReachErr, ran.ReadsErr)
	}
	if ran.Reach.Spawns || ran.Reach.Children != 0 {
		t.Fatalf("want no covered child, got %+v", ran.Reach)
	}
	clips := filepath.Join(data, "datasets", "VidGen")
	handed, opened := filepath.Join(clips, "handed.mp4"), filepath.Join(clips, "opened.mp4")
	want := map[string]string{handed: plan.DataReadDigest(handed), opened: plan.DataReadDigest(opened), clips: plan.LookedDirectory}
	if !maps.Equal(ran.Reads, want) {
		t.Fatalf("the pass holds %v, want the clip it named, the clip it opened and the folder it looked at: %v", ran.Reads, want)
	}
	holds := func() bool {
		t.Helper()
		return matchingData(func() (string, error) { t.Fatal("unexpected whole digest"); return "", nil }).holds(plan.TestResult{Reads: ran.Reads})
	}
	testcheck.WriteTextFile(t, data, "datasets/VidGen/another.mp4", "beside the clips read")
	testcheck.WriteTextFile(t, data, "libraries/lib", "a library no child loaded")
	if !holds() {
		t.Error("a clip beside the ones read, or a library no child loaded, cost the pass its credit")
	}
	testcheck.WriteTextFile(t, data, "datasets/VidGen/handed.mp4", "a changed clip of another size")
	if holds() {
		t.Error("the pass kept its credit after the clip it named for its decoder changed")
	}
}

// TestCoveredChildReadsKeepOnlyTheirModelAndCheckpoint verifies that a
// parent's stat cannot hide a child's directory read or an absent candidate.
func TestCoveredChildReadsKeepOnlyTheirModelAndCheckpoint(t *testing.T) {
	t.Parallel()
	base := t.TempDir()
	model := filepath.Join(base, "models", "chosen")
	testcheck.WriteTextFile(t, base, "models/chosen/encoder/config.json", "{}")
	testcheck.WriteTextFile(t, base, "parent.log", "stat "+model+"\n")
	testcheck.WriteTextFile(t, base, "child.log", base+"\nmodels/chosen\ncheckpoints/optional/adapter_config.json\n")
	ran := LaneTestRun{Reach: plan.ExecutedReach{Children: 1}}
	reads := testcheck.Must(logReads(LaneTest{Root: base}, ran, base, filepath.Join(base, "parent.log"), filepath.Join(base, "child.log")))(t)
	holds := func() bool {
		t.Helper()
		match := matchingData(func() (string, error) { t.Fatal("unknown input set"); return "", nil }).holds
		return match(plan.TestResult{Reads: reads})
	}
	for _, name := range []string{"models/other/file", "checkpoints/other/config.json"} {
		testcheck.WriteTextFile(t, base, name, "other")
	}
	if !holds() {
		t.Fatal("unrelated install revoked a child pass")
	}
	testcheck.WriteTextFile(t, base, "checkpoints/optional/adapter_config.json", "{}")
	if holds() {
		t.Fatal("new optional adapter did not revoke credit")
	}
	testcheck.NoError(t, os.Remove(filepath.Join(base, "checkpoints", "optional", "adapter_config.json")))
	if !holds() {
		t.Fatal("did not recover after restoring absence")
	}
	testcheck.WriteTextFile(t, base, "models/chosen/encoder/config.json", "changed config")
	if holds() {
		t.Fatal("parent stat hid a child model edit")
	}
}
