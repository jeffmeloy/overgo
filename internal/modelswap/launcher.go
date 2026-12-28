package modelswap

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/processcontrol"
)

// ServerLauncher launches the overgo server binary as the child for a
// servable: one child at a time over the shared store, listening on a
// loopback port picked at launch.
type ServerLauncher struct {
	// Binary is the built overgo server executable.
	Binary string
	// Store is the OvergoDB root every child serves over.
	Store string
	// Dir is the working directory the child runs in; empty inherits the
	// launcher's, which must be the repository root the server reads its
	// policy documents from.
	Dir string
	// Output receives the child's diagnostics. It defaults to stderr,
	// independent of the supervisor's own logger.
	Output io.Writer
	// Workspaces is the operator's launch declaration; every child enables
	// the same workspaces, so a swap never loses a tab.
	Workspaces Workspaces
	// MaxTokens is the most tokens a child accepts for one reply (its
	// -max-tokens); zero keeps the recipe policy's. A model let think
	// before it answers needs more than the policy's 4096: the local
	// worker's every thinking request was refused at that bound
	// (loop-proof/reply-bound).
	MaxTokens int
	// Shared lets a child share the card with other runs, on a machine that marks its card as shared
	// (processcontrol.ShareSetting): a server a person uses, which nothing times, so its models stay loaded while a
	// commit's tests run beside it. A launcher that leaves it unset starts children that take the whole card, as a
	// run that is timed must.
	Shared bool
}

// Workspaces names the server workspaces a launch enables beyond serving.
type Workspaces struct {
	// Training enables the recipe-bound training workspace (-training).
	Training bool
	// ModelBuilder enables the corpus-derived model builder (-model-builder).
	ModelBuilder bool
}

// arguments renders the declaration as the server flags it enables.
func (w Workspaces) arguments() []string {
	var flags []string
	if w.Training {
		flags = append(flags, "-training")
	}
	if w.ModelBuilder {
		flags = append(flags, "-model-builder")
	}
	return flags
}

// Launch starts one child server for the servable and returns before
// readiness; Ready waits for the child's own listening announcement.
func (l ServerLauncher) Launch(ctx context.Context, servable Servable) (Process, error) {
	if l.Binary == "" || l.Store == "" {
		return nil, errors.New("model swap: launcher requires a server binary and a store")
	}
	if servable.Location == "" {
		return nil, fmt.Errorf("model swap: servable %q has no on-disk location", servable.Name)
	}
	// The child's contexts wait for the card's turn as it loads (card-turn).
	return l.launch(ctx, servable)
}

// launch starts the child.
func (l ServerLauncher) launch(ctx context.Context, servable Servable) (*serverProcess, error) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	port := listener.Addr().(*net.TCPAddr).Port
	if err := listener.Close(); err != nil {
		return nil, err
	}
	address := "127.0.0.1:" + strconv.Itoa(port)
	// The child self-reports the servable's name so the GUI's model pill
	// (and the proxy's self-identity short-circuit) track the swap.
	arguments := append([]string{"-listen", address, "-model-id", servable.Name}, l.Workspaces.arguments()...)
	if l.MaxTokens > 0 {
		arguments = append(arguments, "-max-tokens", strconv.Itoa(l.MaxTokens))
	}
	// The child logs its bound listener; the announcement is the readiness
	// signal. Its last output also rides a failed exit, so a child that ends
	// before serving says why in the swap error, not only on the console.
	output := new(processcontrol.TailWriter)
	announced := processcontrol.WatchLine(io.MultiWriter(cmp.Or(l.Output, io.Writer(os.Stderr)), output), processcontrol.ListeningAnnouncement+address)
	env := dataroot.EnvWith(os.Environ(), filepath.Dir(l.Store))
	if l.Shared {
		env = append(env, processcontrol.ShareSetting())
	}
	command := processcontrol.Command{
		Path:   l.Binary,
		Args:   append(arguments, servable.Location),
		Dir:    l.Dir,
		Env:    env,
		Stdout: announced,
		Stderr: announced,
	}
	supervised, err := processcontrol.Start(ctx, command)
	if err != nil {
		return nil, err
	}
	exited, ended := make(chan error, 1), make(chan struct{})
	go func() {
		receipt, waitErr := supervised.Wait(context.WithoutCancel(ctx))
		if receipt.ExitCode == processcontrol.ResourceBusyExitCode && !receipt.TreeTerminated {
			waitErr = processcontrol.ErrResourceBusy
		} else if receipt.ExitCode == processcontrol.DeviceMemoryExitCode && !receipt.TreeTerminated {
			waitErr = processcontrol.ErrDeviceMemory
		} else {
			waitErr = cmp.Or(waitErr, fmt.Errorf("server exited with status %d", receipt.ExitCode))
			// The drains have finished once Wait returns, so the tail is whole.
			if last := strings.TrimSpace(output.Tail()); last != "" {
				waitErr = fmt.Errorf("%w; its last output: %s", waitErr, last)
			}
		}
		exited <- waitErr
		close(exited)
		close(ended)
	}()
	// Match serverKey on the environment actually passed at launch. Health
	// is public, but the job probe uses the child's protected sessions route.
	child := &serverProcess{supervised: supervised, exited: exited, ended: ended, announced: announced.Line(), url: "http://" + address}
	for _, entry := range env {
		if key, ok := strings.CutPrefix(entry, "OVERGO_API_KEY="); ok {
			child.apiKey = strings.TrimSpace(key)
		}
	}
	return child, nil
}

type serverProcess struct {
	supervised *processcontrol.Supervised
	// exited delivers the child's Wait result; a child that dies during
	// startup fails Ready at once.
	exited chan error
	// ended closes once the child has ended, for every reader; exited's one value goes to the first.
	ended chan struct{}
	// announced delivers the child's listening line once its socket is bound.
	announced <-chan string
	url       string
	apiKey    string
}

// URL is the child's loopback base address.
func (p *serverProcess) URL() string { return p.url }

// Exited closes when the child has ended.
func (p *serverProcess) Exited() <-chan struct{} { return p.ended }

// Ready waits for the child's listening announcement, its exit, or the
// context's end, then confirms the bound listener answers health once --
// model load time is the wait, and the child itself reports its end.
func (p *serverProcess) Ready(ctx context.Context) error {
	select {
	case <-p.announced:
	case exit := <-p.exited:
		exit = cmp.Or(exit, errors.New("child exited without serving"))
		return fmt.Errorf("child server exited before becoming ready: %w", exit)
	case <-ctx.Done():
		return ctx.Err()
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, p.url+"/health", nil)
	if err != nil {
		return err
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return fmt.Errorf("child server announced its listener but did not answer health: %w", err)
	}
	response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("child server health answered status %d", response.StatusCode)
	}
	return nil
}

// CheckIdle requires an affirmative answer from this child. A missing
// field, failed request or older server cannot establish that it is idle.
func (p *serverProcess) CheckIdle(ctx context.Context) error {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, p.url+"/runtime/sessions", nil)
	if err != nil {
		return err
	}
	if p.apiKey != "" {
		request.Header.Set("Authorization", "Bearer "+p.apiKey)
	}
	// Only this child may receive the credential or declare itself idle.
	client := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	response, err := client.Do(request)
	if err != nil {
		return fmt.Errorf("model swap: checking child jobs: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("model swap: checking child jobs returned %s", response.Status)
	}
	var state struct {
		Ready *bool `json:"swap_ready"`
	}
	decoder := json.NewDecoder(response.Body)
	if err := decoder.Decode(&state); err != nil {
		return fmt.Errorf("model swap: reading child jobs: %w", err)
	}
	if _, err := decoder.Token(); err != io.EOF {
		return errors.New("model swap: unexpected content after child job status")
	}
	if state.Ready == nil {
		return errors.New("model swap: child did not report job readiness")
	}
	if !*state.Ready {
		return fmt.Errorf("model swap: wait for active or queued work to finish: %w", processcontrol.ErrResourceBusy)
	}
	return nil
}

// Stop terminates the child process tree and reaps it.
func (p *serverProcess) Stop() error {
	if p.supervised == nil {
		return nil
	}
	if err := p.supervised.Terminate(); err != nil {
		return err
	}
	<-p.exited
	return nil
}
