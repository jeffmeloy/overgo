package record

import (
	"crypto/sha256"
	"debug/buildinfo"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/processmeasure"
	"overgo/internal/strictjson"
)

// WanClock names one isolated invocation of the official Wan benchmarks.
// Only wall has neither instrumentation nor pre-encode frame copies.
type WanClock struct {
	Variant   string
	Preset    string
	Mode      string
	OpsCommit string `json:",omitempty"`
	OpsSHA256 string `json:",omitempty"`
}

// WanRequest holds the geometry and guidance counts of a benchmark request.
type WanRequest struct {
	Width, Height, Frames, Steps, Passes int
	Fit, HeldOut                         int64
}

// WanRequests lists the scorecard clocks and the shorter official T2V request.
// Passes include the extra skip-layer guidance calls on InP and Control.
var WanRequests = map[string]WanRequest{
	"t2v-33f":           {832, 480, 33, 30, 60, 10101, 20101},
	"t2v-81f":           {832, 480, 81, 50, 100, 10101, 20101},
	"inp-published":     {480, 768, 81, 20, 55, 10201, 20201},
	"control-published": {960, 544, 77, 20, 55, 10301, 20301},
	"camera-zoom-in":    {832, 480, 81, 20, 40, 10401, 20401},
}

// WanPreset names the benchmark and frame folder for one speed setting.
func WanPreset(preset string) string {
	if preset == "" {
		return "workflow-precision"
	}
	return preset
}

// Name identifies the sitting within one build.
func (w WanClock) Name() string {
	name := w.Variant + "-" + WanPreset(w.Preset) + "-" + w.Mode
	if w.OpsSHA256 != "" {
		name += "-" + w.OpsSHA256
	}
	return name
}

// Check verifies the three runs of one benchmark against its exact request.
func (w WanClock) Check(t Timing, commit string, machine Machine) error {
	request, ok := WanRequests[w.Variant]
	if !ok || w.Preset != "" && w.Preset != "eight-bit-attention" || !slices.Contains([]string{"wall", "launches", "allocations", "profile"}, w.Mode) {
		return fmt.Errorf("unknown Wan sitting %q", w.Name())
	}
	names := [...]string{"pass-1", "pass-2", "seed-2"}
	if _, err := time.Parse(time.RFC3339, t.At); err != nil || !t.Committed || len(t.Changed) != 0 || commit == "" || t.Commit != commit || t.Machine != machine || len(t.Runs) != len(names) {
		return errors.Join(err, fmt.Errorf("incomplete or mismatched Wan clock %s at %q", w.Name(), t.At))
	}
	traced, allocated := w.Mode == "launches" || w.Mode == "profile", w.Mode == "allocations"
	for i, run := range t.Runs {
		if run.Recorded != names[i] || len(run.Sections) != 1 {
			return fmt.Errorf("%s: expected one %s section", w.Name(), names[i])
		}
		s := run.Sections[0]
		seed := request.Fit
		if run.Recorded == "seed-2" {
			seed = request.HeldOut
		}
		encoded := slices.ContainsFunc(s.Parts, func(p Part) bool { return p.Part == "text encoder run" && p.Milliseconds > 0 })
		if s.OpsSHA256 != w.OpsSHA256 || s.Section != w.Variant || s.Preset != w.Preset || s.Seed != seed || s.Steps != request.Steps || s.Passes != request.Passes ||
			run.Milliseconds != s.Milliseconds || run.ComfyMs != s.ComfyMs || s.SamplingMs <= 0 || s.SamplingMs > s.Milliseconds ||
			s.PeakDeviceBytes == 0 || s.KernelLaunches == 0 || encoded != (i == 0) ||
			(len(s.Launches) > 0) != traced || (s.GraphLaunches == 0) != traced ||
			(s.AllocatedBytes > 0) != allocated || (s.AllocatedObjects > 0) != allocated {
			return fmt.Errorf("%s: mismatched request, timing or instrumentation for %s", w.Name(), run.Recorded)
		}
		attention := false
		for _, l := range s.Launches {
			if l.Kernel == "" || l.Launches <= 0 || l.Milliseconds < 0 {
				return fmt.Errorf("%s: invalid launch on %s", w.Name(), run.Recorded)
			}
			if l.Phase == processmeasure.LaunchPhaseKernel && l.Attention != nil {
				attention = true
			}
		}
		if traced && !attention {
			return fmt.Errorf("%s: no executed attention on %s", w.Name(), run.Recorded)
		}
	}
	return nil
}

// WanBuild binds a clean benchmark to its compiler, device, libraries and inputs.
type WanBuild struct {
	Commit, SHA256, Compiler, Device, Inputs string
	Machine                                  Machine
}

// WanReceipt binds the timing and the three raw clips to the build that produced them.
type WanReceipt struct {
	Build        WanBuild
	Clock        WanClock
	TimingSHA256 string
	RGB          [3]string
}

// WanFrame names a pre-encode frame relative to the capture root.
func (w WanClock) WanFrame(root string, run RunTime, frame int) string {
	r := WanRequests[w.Variant]
	return filepath.Join(root, w.Variant, WanPreset(w.Preset), fmt.Sprintf("%s-%d", run.Recorded, run.Sections[0].Seed), fmt.Sprintf("%03d-%dx%d.rgb", frame, r.Width, r.Height))
}

// Inspect reads exactly one complete sitting, including its pixels for a profile.
func (w WanClock) Inspect(dir string, build WanBuild) (WanReceipt, Timing, error) {
	var t Timing
	receipt := WanReceipt{Build: build, Clock: w}
	raw, err := os.ReadFile(filepath.Join(dir, "timing.jsonl"))
	if err != nil {
		return receipt, t, err
	}
	if err := strictjson.DecodeBytes(raw, &t); err != nil {
		return receipt, t, err
	}
	if err := w.Check(t, build.Commit, build.Machine); err != nil {
		return receipt, t, err
	}
	receipt.TimingSHA256 = fmt.Sprintf("%x", sha256.Sum256(raw))
	if w.Mode == "profile" {
		r := WanRequests[w.Variant]
		for i, run := range t.Runs {
			digest := sha256.New()
			folder := filepath.Dir(w.WanFrame(dir, run, 0))
			frames, err := os.ReadDir(folder)
			if err != nil {
				return receipt, t, err
			}
			if len(frames) != r.Frames {
				return receipt, t, fmt.Errorf("%s: got %d frames, want %d", folder, len(frames), r.Frames)
			}
			for frame := range r.Frames {
				path := w.WanFrame(dir, run, frame)
				pixels, err := os.ReadFile(path)
				if err != nil {
					return receipt, t, err
				}
				if len(pixels) != 3*r.Width*r.Height {
					return receipt, t, fmt.Errorf("incomplete frame %s", path)
				}
				digest.Write(pixels)
			}
			receipt.RGB[i] = hex.EncodeToString(digest.Sum(nil))
		}
		if receipt.RGB[0] != receipt.RGB[1] || receipt.RGB[0] == receipt.RGB[2] {
			return receipt, t, errors.New("the Wan profile has mismatched repeat or repeated held-out RGB")
		}
	}
	return receipt, t, nil
}

// Read verifies a published sitting before resuming it or using it as a control.
func (w WanClock) Read(root string, build WanBuild) (Timing, error) {
	dir := filepath.Join(root, w.Name())
	raw, err := os.ReadFile(filepath.Join(dir, "receipt.json"))
	if err != nil {
		return Timing{}, err
	}
	var saved WanReceipt
	if err := strictjson.DecodeBytes(raw, &saved); err != nil {
		return Timing{}, err
	}
	actual, t, err := w.Inspect(dir, build)
	if err != nil {
		return Timing{}, err
	}
	if saved != actual {
		return Timing{}, fmt.Errorf("%s: timing, pixels or build differ from the recorded sitting", w.Name())
	}
	return t, nil
}

// CheckWanBuild verifies both Go's embedded source stamp and the exact
// executable, including when the file changed between two sittings.
func CheckWanBuild(path string, build WanBuild) error {
	info, err := buildinfo.ReadFile(path)
	if err != nil {
		return err
	}
	settings := map[string]string{}
	for _, setting := range info.Settings {
		settings[setting.Key] = setting.Value
	}
	if info.Path != "overgo/internal/latentvideo.test" || settings["-tags"] != "modeltest" || settings["vcs.revision"] != build.Commit ||
		settings["vcs.modified"] != "false" || info.GoVersion != build.Compiler {
		return errors.New("the Wan executable lacks the clean pinned modeltest build")
	}
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	hash := sha256.New()
	_, err = io.Copy(hash, file)
	if err := errors.Join(err, file.Close()); err != nil {
		return err
	}
	if hex.EncodeToString(hash.Sum(nil)) != build.SHA256 {
		return errors.New("the Wan executable SHA-256 mismatch")
	}
	return nil
}

// ReadWanBuild checks the pinned source and executable before any replay.
func ReadWanBuild(root string) (WanBuild, error) {
	var build WanBuild
	raw, err := os.ReadFile(filepath.Join(root, "build", "pin.json"))
	if err != nil {
		return build, err
	}
	if err := strictjson.DecodeBytes(raw, &build); err != nil {
		return build, err
	}
	if build.Commit == "" || build.Commit != filepath.Base(root) || build.Inputs == "" || build.Machine.Host == "" {
		return build, errors.New("the Wan build has the wrong source commit")
	}
	return build, CheckWanBuild(filepath.Join(root, "build", "wan-clock.test"), build)
}
