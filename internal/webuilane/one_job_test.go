package webuilane

import (
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// shellJobs are the shell's jobs that stand in a file of their own, each with the functions that do it: the
// conversation rail, the model pill and its picker, the status line, and the offline card.
var shellJobs = map[string][]string{
	"rail.js":         {"refreshConversations", "openConversation", "historyRow", "rememberConversation"},
	"model_picker.js": {"wireModelPicker", "renderModelSelection", "bindTaskModel", "modelNames", "supportTag", "openLibrary"},
	"status_line.js":  {"refreshStatus", "memoryBar", "followStatus"},
	"offline.js":      {"offlineCard"},
}

// composerFile is the script that holds the message box and the thread it writes to.
const composerFile = "composer.js"

// composerHolders are the two functions the message box's and the thread's jobs had stood inside.
var composerHolders = []string{"composer", "thread"}

// composerParts are the functions that do the message box's and the thread's jobs: a file's row and its preparation,
// its transcript, the transcription models, sending, dictation, and the thread's tool and media cards and its reading
// of a reply aloud.
var composerParts = []string{
	"renderAttachments", "prepareFile", "addFile", "removeFile", "reloadStored", "transcribeFile", "offerTranscript",
	"loadTranscriptionChoices", "attachmentParts", "setBusy", "submit", "dictationControl", "toolCard", "mediaCard",
	"readAloud", "speechCapability",
}

// declaredAt is where name is declared as a function in code, a script's tokens without its comments: the index of
// each declaration's function word.
func declaredAt(code []jsToken, name string) []int {
	var found []int
	for index, token := range code {
		if token.is(jsIdentifier, "function") && index+2 < len(code) && code[index+1].is(jsIdentifier, name) && code[index+2].is(jsPunctuator, "(") {
			found = append(found, index)
		}
	}
	return found
}

// TestTheClientsFilesHoldOneJobEach holds each of the shell's jobs to a file of its own, and the message box's and the
// thread's jobs to functions of their own (page-structure/files). A shell file declares each of its job's functions
// once, no other script of the client declares one, and the page lists the file after the shell's, whose client and
// shell object it reads as it runs: the jobs had stood in boot.js beside the client and the loader, 1,398 lines, so a
// change to the picker was read in the file that also routes the tabs. The composer's file declares each part once,
// outside the composer and the thread: they had been inner functions of those two, 406 lines and 315, so a change to
// attachments was reviewed inside the function that also sends a turn.
func TestTheClientsFilesHoldOneJobEach(t *testing.T) {
	t.Parallel()
	sources := clientJavaScript(t)
	page := string(testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path.Dir(StylesheetPath)), "index.html")))(t))
	shell := strings.Index(page, `src="/boot.js"`)
	if shell < 0 {
		t.Fatal("the page does not list boot.js")
	}
	for file, names := range shellJobs {
		if sources[file] == "" {
			t.Errorf("the client holds no %s; want the job in a file of its own", file)
			continue
		}
		for _, name := range names {
			for other, source := range sources {
				declared := declares(source, name)
				if other == file && declared != 1 {
					t.Errorf("%s declares %s %d times; want once", file, name, declared)
				}
				if other != file && declared != 0 {
					t.Errorf("%s declares %s %d times; want it declared in %s alone", other, name, declared, file)
				}
			}
		}
		if listed := strings.Index(page, `src="/`+file+`"`); listed < shell {
			t.Errorf("the page lists %s at %d and boot.js at %d; want the file after the shell's, which it reads as it runs", file, listed, shell)
		}
	}

	var code []jsToken
	for _, token := range tokenizeJS(sources[composerFile]) {
		if token.kind != jsComment {
			code = append(code, token)
		}
	}
	type span struct {
		name       string
		start, end int
	}
	var holders []span
	for _, name := range composerHolders {
		declared := declaredAt(code, name)
		if len(declared) != 1 {
			t.Fatalf("%s declares %s %d times; want once", composerFile, name, len(declared))
		}
		holders = append(holders, span{name, declared[0], closing(code, closing(code, declared[0]+2)+1)})
	}
	for _, name := range composerParts {
		declared := declaredAt(code, name)
		if len(declared) != 1 {
			t.Errorf("%s declares %s %d times; want once", composerFile, name, len(declared))
			continue
		}
		for _, holder := range holders {
			if declared[0] > holder.start && declared[0] < holder.end {
				t.Errorf("%s declares %s inside %s; want it a function of its own, given what it reads", composerFile, name, holder.name)
			}
		}
	}
}
