// Command bookstudio makes films with a running overgo server, from a terminal or a script: it does each of BookStudio's
// operations (bookstudio.Operations) by its route, follows a film while it is made, and saves what a film gives.
package main

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/bookstudio"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
)

func main() {
	clioptions.MainWithArguments("bookstudio", run)
}

func run(args []string, output io.Writer) error {
	flags := flag.NewFlagSet("bookstudio", flag.ContinueOnError)
	flags.SetOutput(output)
	at := flags.String("server", "http://127.0.0.1:8080", "the overgo server; OVERGO_API_KEY holds its key, when it has one")
	flags.Usage = func() { usage(flags) }
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() == 0 {
		flags.Usage()
		return nil
	}
	given := url.Values{}
	for _, each := range flags.Args()[1:] {
		name, text, assigned := strings.Cut(each, "=")
		if !assigned {
			return fmt.Errorf("%q is not name=value", each)
		}
		if file, named := strings.CutPrefix(text, "@"); named {
			content, err := os.ReadFile(file)
			if err != nil {
				return err
			}
			text = string(content)
		}
		given.Add(name, text)
	}
	from := studio{address: strings.TrimSuffix(*at, "/"), key: strings.TrimSpace(os.Getenv("OVERGO_API_KEY"))}
	ctx := context.Background()
	if name := flags.Arg(0); name == "bundle" || name == "restore" || name == "peer-draw" {
		if flags.NFlag() != 0 {
			return errors.New("local operations use OVERGO_DATA_ROOT, omit -server")
		}
		return transfer(ctx, name, given, output)
	}
	if flags.Arg(0) == "save" {
		return from.save(ctx, given)
	}
	operation, err := bookstudio.OperationNamed(flags.Arg(0))
	if err != nil {
		return err
	}
	answer, err := from.do(ctx, operation, given)
	if err != nil {
		return err
	}
	if operation.Name == "make" {
		return from.follow(ctx, given.Get("film"), answer, output)
	}
	var indented bytes.Buffer
	if err := json.Indent(&indented, answer, "", "  "); err != nil {
		return err
	}
	_, err = fmt.Fprintln(output, strings.TrimSpace(indented.String()))
	return err
}

// usage lists the operations with what each is asked with, as the server's agents read them.
func usage(flags *flag.FlagSet) {
	to := flags.Output()
	fmt.Fprint(to, "bookstudio [-server address] operation [name=value ...]\n\n"+
		"A value is a text, or JSON where the operation takes more than a text. @file gives what a file holds. A list is its name\n"+
		"given again for each value: at=script at=title. make follows its run, which goes on when this command is stopped.\n\n")
	flags.PrintDefaults()
	for _, each := range bookstudio.Operations() {
		fmt.Fprintf(to, "\n%s: %s\n", each.Name, each.Says)
		for _, field := range each.Fields() {
			says, _ := field.Shape["description"].(string)
			fmt.Fprintf(to, "  %-8s %s\n", field.Name, says)
		}
	}
	fmt.Fprint(to, "\nsave: Writes what a film gives to a file.\n  film     \n  part     film, subtitles, or export, a zip archive for an editing program.\n  to       The file.\n")
	fmt.Fprint(to, "\nLocal operations use OVERGO_DATA_ROOT without a server.\n  bundle film=ID to=project.zip\n  restore from=project.zip\n"+
		"  peer-draw peer=NAME film=ID of=SUBJECT [outfit=NAME] [approve=DIGEST]\n"+
		"    Set OVERGO_DRAW_PEER to JSON with name, server (HTTPS origin) and recipe (the film's draw or redraw recipe ID).\n"+
		"    Set OVERGO_DRAW_PEER_KEY for authentication. Review the offline preview, then repeat with approve= to upload only the listed inputs.\n")
}

func transfer(ctx context.Context, name string, given url.Values, output io.Writer) (err error) {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	if name == "peer-draw" {
		for k, v := range given {
			if len(v) != 1 || v[0] == "" || (k != "peer" && k != "film" && k != "of" && k != "outfit" && k != "approve") {
				return fmt.Errorf("invalid peer-draw argument %q", k)
			}
		}
		var peer bookstudio.DrawPeer
		if err := strictjson.DecodeBytes([]byte(os.Getenv("OVERGO_DRAW_PEER")), &peer); err != nil {
			return fmt.Errorf("OVERGO_DRAW_PEER: %w", err)
		}
		peer.Key = strings.TrimSpace(os.Getenv("OVERGO_DRAW_PEER_KEY"))
		open := overgodb.OpenReadOnly
		if given.Get("approve") != "" {
			open = overgodb.Open
		}
		db, err := open(roots.Store)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, db.Close()) }()
		st := bookstudio.Studio{Store: db, Folder: roots.Films()}
		pic := bookstudio.Picture{Of: given.Get("of"), Outfit: given.Get("outfit")}
		draw, err := st.DrawOnPeer(ctx, peer, given.Get("peer"), given.Get("film"), pic, given.Get("approve"))
		if err != nil {
			return err
		}
		return json.NewEncoder(output).Encode(draw)
	}
	if name == "bundle" {
		if len(given) != 2 || given.Get("film") == "" || given.Get("to") == "" {
			return errors.New("bundle needs film= and to=")
		}
		db, err := overgodb.OpenReadOnly(roots.Store)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, db.Close()) }()
		st := bookstudio.Studio{Store: db, Folder: roots.Films()}
		return writeFile(given.Get("to"), func(w io.Writer) error {
			return st.ExportBundle(ctx, given.Get("film"), w)
		})
	}
	if len(given) != 1 || given.Get("from") == "" {
		return errors.New("restore needs from=")
	}
	archive, err := zip.OpenReader(given.Get("from"))
	if err != nil {
		return err
	}
	defer archive.Close()
	db, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	st := bookstudio.Studio{Store: db, Folder: roots.Films()}
	saved, err := st.ImportBundle(ctx, &archive.Reader)
	if err != nil {
		return err
	}
	return json.NewEncoder(output).Encode(saved)
}

// studio is a server that keeps films.
type studio struct{ address, key string }

// ask sends a request, and gives the body of its answer. An answer that refuses is an error with the server's reason.
func (s studio) ask(ctx context.Context, method, path string, body []byte) (io.ReadCloser, error) {
	request, err := http.NewRequestWithContext(ctx, method, s.address+"/bookstudio/"+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	if s.key != "" {
		request.Header.Set("Authorization", "Bearer "+s.key)
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return nil, err
	}
	if response.StatusCode == http.StatusOK {
		return response.Body, nil
	}
	defer response.Body.Close()
	var refused struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.NewDecoder(response.Body).Decode(&refused); err != nil {
		return nil, fmt.Errorf("the server answered %s", response.Status)
	}
	return nil, errors.New(refused.Error.Message)
}

// do has the server do an operation.
func (s studio) do(ctx context.Context, operation bookstudio.Operation, given url.Values) ([]byte, error) {
	asked, err := operation.Asked(given)
	if err != nil {
		return nil, err
	}
	method, path := http.MethodPost, operation.Name
	if operation.Reads {
		method, path, asked = http.MethodGet, path+"?"+given.Encode(), nil
	}
	answer, err := s.ask(ctx, method, path, asked)
	if err != nil {
		return nil, err
	}
	defer answer.Close()
	return io.ReadAll(answer)
}

// follow prints what a run says until it ends, and fails with what it could not make.
func (s studio) follow(ctx context.Context, film string, answer []byte, output io.Writer) error {
	progress, err := bookstudio.OperationNamed("progress")
	if err != nil {
		return err
	}
	for {
		var now bookstudio.Progress
		if err := json.Unmarshal(answer, &now); err != nil {
			return err
		}
		for _, line := range now.Said {
			fmt.Fprintln(output, line)
		}
		if !now.Running {
			if now.Left != "" {
				return errors.New(now.Left)
			}
			return nil
		}
		if answer, err = s.do(ctx, progress, url.Values{"film": {film}, "after": {strconv.Itoa(now.Lines)}}); err != nil {
			return err
		}
	}
}

// save writes what a film gives to a file, which is there only when it is whole.
func (s studio) save(ctx context.Context, given url.Values) (err error) {
	to := given.Get("to")
	if to == "" {
		return errors.New("save needs to=, the file to write")
	}
	given.Del("to")
	content, err := s.ask(ctx, http.MethodGet, "file?"+given.Encode(), nil)
	if err != nil {
		return err
	}
	defer content.Close()
	return writeFile(to, func(w io.Writer) error {
		_, err := io.Copy(w, content)
		return err
	})
}

func writeFile(to string, write func(io.Writer) error) error {
	file, err := os.CreateTemp(filepath.Dir(to), ".bookstudio-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	if err := errors.Join(write(file), file.Close()); err != nil {
		return err
	}
	return fsatomic.Replace(file.Name(), to)
}
