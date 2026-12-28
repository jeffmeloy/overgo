package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/server"
	"overgo/internal/testcheck"
)

// TestFilmsAreMadeFromATerminal does BookStudio's operations against a server that asks for a key: a film is started of a
// file, read, changed by one who saw it and not by one who did not, and made as far as it can be without a model.
func TestFilmsAreMadeFromATerminal(t *testing.T) {
	const key = "a key of this test alone"
	t.Setenv("OVERGO_API_KEY", key)
	folder := t.TempDir()
	store := filepath.Join(folder, "store")
	policy, found, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	if err != nil || !found {
		t.Fatalf("no policy to serve by: %v", err)
	}
	handler := testcheck.Must(server.New(server.Config{RuntimePolicy: policy, APIKey: key, Repository: overgodbtest.Create(t, store), OvergoDBPath: store},
		server.GenerationRefused{Reason: "no chat model"}))(t)
	defer handler.Close()
	routes := http.NewServeMux()
	routes.Handle("/", handler)
	routes.HandleFunc("GET /bookstudio/file", func(response http.ResponseWriter, request *http.Request) {
		if asked := request.URL.Query(); asked.Get("part") == "film" && len(asked) == 2 { // a finished film, which this server cannot make
			testcheck.Must(response.Write([]byte("the film")))(t)
			return
		}
		handler.ServeHTTP(response, request)
	})
	running := httptest.NewServer(routes)
	defer running.Close()
	command := func(args ...string) (string, error) {
		var said strings.Builder
		err := run(append([]string{"-server", running.URL + "/"}, args...), &said)
		return said.String(), err
	}
	does := func(want string, args ...string) {
		t.Helper()
		if said, err := command(args...); err != nil || !strings.Contains(said, want) {
			t.Errorf("%v said %q and %v, want %q", args, said, err, want)
		}
	}
	refuses := func(want string, args ...string) {
		t.Helper()
		if said, err := command(args...); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%v said %q and %v, want the refusal %q", args, said, err, want)
		}
	}

	book := filepath.Join(folder, "crossing.txt")
	testcheck.NoError(t, os.WriteFile(book, []byte("Chapter 1\nInes waits on the jetty."), 0o600))
	does(`"film": "crossing"`, "create", "title=Crossing", "book=@"+book, "shots=3", "titles=true")
	does(`"title": "Crossing"`, "films")
	does(`3`, "film", "film=crossing", "at=shots")
	does(`"revision"`, "edit", "film=crossing", "at=script", "at=notes", "was=null", "to=No rain, ever.")
	does("No rain, ever.", "film", "film=crossing", "at=script", "at=notes")
	refuses("changed", "edit", "film=crossing", "at=script", "at=notes", "was=Rain.", "to=Snow.")
	refuses("model", "make", "film=crossing")
	does(`"revision"`, "undo", "film=crossing")

	saved := filepath.Join(folder, "crossing.mp4")
	refuses("not put together yet", "save", "film=crossing", "part=subtitles", "to="+saved)
	if _, err := os.Stat(saved); err == nil {
		t.Error("a file that was refused is there")
	}
	does("", "save", "film=crossing", "part=film", "to="+saved)
	if content := testcheck.Must(os.ReadFile(saved))(t); string(content) != "the film" {
		t.Errorf("the saved film is %q", content)
	}

	refuses("BookStudio does one of", "direct")
	refuses("not name=value", "film", "crossing")
	refuses("colour", "film", "film=crossing", "colour=red")
	usage := testcheck.Must(command())(t)
	for _, operation := range bookstudio.Operations() {
		if !strings.Contains(usage, operation.Name+": "+operation.Says) {
			t.Errorf("the usage leaves out %s", operation.Name)
		}
	}
	t.Setenv("OVERGO_API_KEY", "")
	refuses("", "films")
}

func TestLocalFilmTransfer(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	st := bookstudio.Studio{Store: store, Folder: roots.Films()}
	film := testcheck.Must(st.Create(t.Context(), bookstudio.Film{Script: bookstudio.Script{Title: "River"}}, "book"))(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	path := filepath.Join(t.TempDir(), "river.zip")
	var said strings.Builder
	testcheck.NoError(t, run([]string{"bundle", "film=" + film.ID, "to=" + path}, &said))
	other, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(other.Store))
	testcheck.NoError(t, run([]string{"restore", "from=" + path}, &said))
	if !strings.Contains(said.String(), `"film":"river"`) {
		t.Fatal(said.String())
	}
}
