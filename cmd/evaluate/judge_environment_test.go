package main

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestAnEnvironmentIsNamedAfterTheCardLoads holds a judge's session to the libraries of the card the judge opens on
// (libraries-everywhere/named-after-load). The judge opens at the first question put to it, and its answers are looked
// up under the session's environment before that, so the environment is named before the judge opens, from a reading
// of the card (cublas.CardLibraries, which a fixture stands in for here) that loads nothing: it names the libraries
// the judge's load will run on, and a reading taken after a driver or cuBLAS upgrade names another environment. A card
// whose libraries cannot be read opens no session. The session had been named from what the process had loaded,
// nothing, so a judge's answers outlived an upgrade.
func TestAnEnvironmentIsNamedAfterTheCardLoads(t *testing.T) {
	t.Parallel()
	judge := newCalibrationJudge(t)
	read := answerer{program: judge.identity, projection: modelrecipe.Activation{Definition: recipe.Definition{ID: judge.projection}},
		media: evaluation.MediaRuntime{Model: judge.identity.Model, Recipe: judge.identity.Recipe, Projection: judge.projection}}
	opened := 0
	files := &mediaFiles{root: t.TempDir()}
	runtime := projectionRuntime{mediaFiles: files, identity: read.media, projected: &answeringModel{open: func() (answering, error) {
		opened++
		return blurBlindJudge{files: files, asked: new(int)}, nil
	}}}
	value := manifest{CodeCommit: strings.Repeat("a", 40), Device: device.DefaultOrdinal()}
	card := devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114}
	upgraded := card
	upgraded.Driver = "NVRM version: fixture kernel module 620.10.01"
	named := map[string]string{}
	for name, libraries := range map[string]devicelibraries.Libraries{
		"the card": card.Libraries(130800), "after a cuBLASLt upgrade": card.Libraries(130900), "after a driver upgrade": upgraded.Libraries(130800),
	} {
		session := testcheck.Must(judgeSession(judge.store, judge.store, value, read, runtime, func(ordinal int) (devicelibraries.Libraries, error) {
			if ordinal != value.Device {
				t.Errorf("%s: the reading is of card %d; the judge opens on %d", name, ordinal, value.Device)
			}
			return libraries, nil
		}))(t)
		environment := session.campaign.Authorities().Environment
		if !reflect.DeepEqual(environment.Libraries, libraries) {
			t.Errorf("%s: the judge's session is named under libraries %+v; want %+v", name, environment.Libraries, libraries)
		}
		if other, seen := named[environment.ID.String()]; seen {
			t.Errorf("%s: the judge's session is under %s, the environment of %s", name, environment.ID, other)
		}
		named[environment.ID.String()] = name
	}
	if opened != 0 {
		t.Errorf("naming the session opened the judge %d times; it opens at the first question", opened)
	}
	unread := errors.New("fixture: the card answers nothing")
	if _, err := judgeSession(judge.store, judge.store, value, read, runtime, func(int) (devicelibraries.Libraries, error) {
		return devicelibraries.Libraries{}, unread
	}); !errors.Is(err, unread) {
		t.Errorf("a judge whose card's libraries are unread opened a session: %v", err)
	}
}
