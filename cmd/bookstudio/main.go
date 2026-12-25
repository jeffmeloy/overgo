// Command bookstudio makes films with a running overgo server, from a terminal or a script: it does each of BookStudio's
// operations (bookstudio.Operations) by its route, follows a film while it is made, and saves what a film gives.
package main

import (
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
	"strconv"
	"strings"

	"overgo/internal/bookstudio"
	"overgo/internal/clioptions"
	"overgo/internal/fsatomic"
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
	part := to + ".part"
	file, err := os.Create(part)
	if err != nil {
		return err
	}
	_, err = io.Copy(file, content)
	if err = errors.Join(err, file.Close()); err != nil {
		return errors.Join(err, os.Remove(part))
	}
	return fsatomic.Replace(part, to)
}
