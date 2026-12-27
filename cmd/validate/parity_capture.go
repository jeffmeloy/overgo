package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/cuda/driver"
	"overgo/internal/fsatomic"
	"overgo/internal/gguf"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/parity"
	"overgo/internal/processcontrol"
)

// The binary and its build-local libraries are pinned by filename. llama-debug
// (llama.cpp b13584, examples/debug/debug.cpp) writes the input ids and the
// final logits or unnormalized embeddings as binary arrays.
type referenceSpec struct {
	ModelSHA256 string            `json:"model_sha256"`
	Build       map[string]string `json:"build"`
	Context     int               `json:"context"`
	Date        string            `json:"date"`
	Prompts     []struct {
		Text      string `json:"text"`
		Template  string `json:"template,omitempty"`
		Embedding bool   `json:"embedding,omitempty"`
	} `json:"prompts"`
}

type captureReading struct {
	Card     string `json:"card"`
	Host     string `json:"host"`
	Repeat   string `json:"repeat"`
	Repeated bool   `json:"repeated_bitwise"`
}

type referenceRun func(context.Context, processcontrol.Command, bool) (processcontrol.Receipt, string, error)

func runDebugReference(ctx context.Context, cmd processcontrol.Command, card bool) (processcontrol.Receipt, string, error) {
	hardware := "host"
	var release func() error
	if card {
		name, err := driver.CardTurnOf(0)
		if err != nil {
			return processcontrol.Receipt{}, "", err
		}
		release, err = processcontrol.TakeCard(name, 0, "capture pinned reference", os.Stderr)
		if err != nil {
			return processcontrol.Receipt{}, "", err
		}
		hardware = strings.TrimPrefix(name, processcontrol.CardTurnPrefix)
		cmd.Env = []string{"CUDA_VISIBLE_DEVICES=" + hardware}
	} else {
		cmd.Env = []string{"CUDA_VISIBLE_DEVICES="}
	}
	var log bytes.Buffer
	cmd.Stdout, cmd.Stderr = &log, &log
	receipt, err := processcontrol.Run(ctx, cmd)
	if release != nil {
		err = errors.Join(err, release())
	}
	if err != nil || receipt.ExitCode != 0 {
		return receipt, "", fmt.Errorf("llama-debug exit %d: %v\n%s", receipt.ExitCode, err, log.String())
	}
	if card {
		if err := checkOffload(log.String()); err != nil {
			return receipt, "", err
		}
	}
	return receipt, hardware, nil
}

func checkOffload(log string) error {
	for line := range strings.Lines(log) {
		if _, counts, ok := strings.Cut(line, "load_tensors: offloaded "); ok {
			var loaded, total int
			if _, err := fmt.Sscanf(counts, "%d/%d layers to GPU", &loaded, &total); err != nil {
				return fmt.Errorf("llama-debug layer placement: %w", err)
			}
			if loaded > 0 && loaded == total {
				return nil
			}
			return fmt.Errorf("llama-debug offloaded only %d/%d layers", loaded, total)
		}
	}
	return errors.New("llama-debug did not confirm all layers on the card")
}

func (s referenceSpec) verify(binary, model string) (string, error) {
	if s.Context <= 0 || len(s.Prompts) == 0 || s.Build[filepath.Base(binary)] == "" || !artifact.ValidHexDigest(s.ModelSHA256) {
		return "", errors.New("capture needs model and executable digests, context and prompts")
	}
	for _, name := range slices.Sorted(maps.Keys(s.Build)) {
		if !filepath.IsLocal(name) || filepath.Base(name) != name || !artifact.ValidHexDigest(s.Build[name]) {
			return "", fmt.Errorf("invalid build pin %q", name)
		}
		id, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(filepath.Dir(binary), name))
		if err != nil {
			return "", err
		}
		if id.DigestHex() != s.Build[name] {
			return "", fmt.Errorf("wrong reference build digest for %s", name)
		}
	}
	id, err := artifact.IdentifyFile(artifact.KindModel, model)
	if err != nil {
		return "", err
	}
	if id.DigestHex() != s.ModelSHA256 {
		return "", errors.New("wrong reference model digest")
	}
	data, err := json.Marshal(s.Build)
	if err != nil {
		return "", err
	}
	return artifact.SHA256Hex(data), nil
}

func captureReference(ctx context.Context, flags *flag.FlagSet, args []string, run referenceRun) error {
	spec := flags.String("spec", "", "JSON model and build digests, context, fixed date and prompts")
	model := flags.String("model", "", "single-file GGUF")
	binary := flags.String("binary", "", "pinned llama-debug executable")
	out := flags.String("out", "", "new capture directory")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *spec == "" || *model == "" || *binary == "" || *out == "" {
		return errors.New("capture requires -spec, -model, -binary and -out")
	}
	var s referenceSpec
	if err := jsonfile.DecodeStrict(*spec, &s); err != nil {
		return err
	}
	_, err := fsatomic.PublishDirectory(filepath.Dir(*out), filepath.Base(*out), 0700, func(dir string) error {
		return s.capture(ctx, *binary, *model, dir, run)
	})
	return err
}

func (s referenceSpec) capture(ctx context.Context, binary, model, dir string, run referenceRun) error {
	at, err := time.Parse(time.DateOnly, s.Date)
	if err != nil {
		return err
	}
	exe, err := filepath.Abs(binary)
	if err != nil {
		return err
	}
	build, err := s.verify(exe, model)
	if err != nil {
		return err
	}
	file, err := gguf.Open(model)
	if err != nil {
		return err
	}
	defer file.Close()
	if len(file.SourcePaths()) != 1 {
		return errors.New("capture needs a pin covering the whole model, split GGUF unsupported")
	}
	tokens, _ := file.MetadataValue("tokenizer.ggml.tokens")
	vocab, _ := tokens.Data.([]string)
	arch, _ := file.MetadataValue("general.architecture")
	width, _ := file.MetadataValue(fmt.Sprint(arch.Data) + ".embedding_length")
	hidden, _ := width.Data.(uint32)
	if len(vocab) == 0 {
		return errors.New("capture requires a vocabulary")
	}

	var readings []captureReading
	for i, p := range s.Prompts {
		text := p.Text
		if p.Template != "" {
			text, err = inference.NewChatJinjaEnvAt(at).Render(p.Template, map[string]any{"prompt": p.Text})
			if err != nil {
				return err
			}
		}
		if text == "" || strings.ContainsRune(text, 0) {
			return fmt.Errorf("invalid prompt %d", i)
		}
		base := parity.Record{Build: build, ModelSHA256: s.ModelSHA256, Prompt: text, TemplateDate: s.Date, Precision: "f32"}
		trial := debugTrial{exe: exe, model: model, dir: dir, context: s.Context, vocab: len(vocab), base: base, run: run}
		if p.Embedding {
			if hidden == 0 {
				return errors.New("unknown embedding width")
			}
			trial.width = int(hidden)
		}
		reading, err := trial.capture(ctx, i)
		if err != nil {
			return fmt.Errorf("prompt %d: %w", i, err)
		}
		readings = append(readings, reading)
	}
	if err := jsonfile.Write(filepath.Join(dir, "index.json"), struct {
		Spec     referenceSpec    `json:"spec"`
		Readings []captureReading `json:"readings"`
	}{s, readings}, 0600); err != nil {
		return err
	}
	return ctx.Err()
}

type debugTrial struct {
	exe, model, dir       string
	context, vocab, width int
	base                  parity.Record
	run                   referenceRun
}

func (d debugTrial) capture(ctx context.Context, i int) (captureReading, error) {
	prefix := strconv.Itoa(i) + "-"
	reading := captureReading{Card: prefix + "card.json", Host: prefix + "host.json", Repeat: prefix + "repeat.json"}
	card, x, err := d.execute(ctx, reading.Card, true)
	if err != nil {
		return reading, err
	}
	host, y, err := d.execute(ctx, reading.Host, false)
	if err != nil {
		return reading, err
	}
	repeat, z, err := d.execute(ctx, reading.Repeat, true)
	if err != nil {
		return reading, err
	}
	if card.Hardware != repeat.Hardware || host.Hardware == card.Hardware ||
		!slices.Equal(card.TokenIDs, host.TokenIDs) || !slices.Equal(card.TokenIDs, repeat.TokenIDs) {
		return reading, errors.New("reference hardware or token ids changed")
	}
	card.Stages[0].Bound, reading.Repeated, err = parity.Calibrate(x, y, z)
	if err != nil {
		return reading, err
	}
	for name, record := range map[string]parity.Record{reading.Card: card, reading.Host: host, reading.Repeat: repeat} {
		if err := jsonfile.Write(filepath.Join(d.dir, name), record, 0600); err != nil {
			return reading, err
		}
	}
	return reading, nil
}

func (d debugTrial) execute(ctx context.Context, index string, card bool) (parity.Record, []float32, error) {
	record := d.base
	tmp, err := os.MkdirTemp(d.dir, "debug-*")
	if err != nil {
		return record, nil, err
	}
	defer os.RemoveAll(tmp)
	args := []string{"--model", d.model, "--prompt", record.Prompt, "--no-escape", "--no-warmup", "--fit", "off", "--ctx-size", strconv.Itoa(d.context), "--verbose", "--save-logits", "--logits-output-dir", tmp}
	if card {
		args = append(args, "--device", "CUDA0", "--gpu-layers", "all")
	} else {
		args = append(args, "--device", "none", "--gpu-layers", "0", "--no-op-offload", "--no-kv-offload")
	}
	stem := strings.TrimSuffix(filepath.Base(d.model), filepath.Ext(d.model))
	path := filepath.Join(tmp, "llamacpp-"+stem)
	stage := parity.RecordStage{Name: "logits", Asset: strings.TrimSuffix(index, ".json") + ".f32", Bound: parity.Bound{Bits: true}}
	if d.width != 0 {
		args = append(args, "--embedding", "--pooling", "none", "--embd-normalize", "-1")
		stage.Name = "embeddings"
		path += "-embeddings"
	}
	record.CapturedAt = time.Now().UTC()
	receipt, hardware, err := d.run(ctx, processcontrol.Command{Path: d.exe, Args: args}, card)
	if err != nil {
		return record, nil, err
	}
	record.Hardware, record.Wall, record.PeakBytes = hardware, time.Duration(receipt.WallNS), receipt.PeakResidentBytes
	if hardware == "" || record.Wall <= 0 || record.PeakBytes == 0 {
		return record, nil, errors.New("incomplete reference process receipt")
	}
	ids, err := os.ReadFile(path + "-tokens.bin")
	if err != nil {
		return record, nil, err
	}
	if len(ids) == 0 || len(ids)%binaryschema.Uint32Bytes != 0 || len(ids)/binaryschema.Uint32Bytes > d.context {
		return record, nil, errors.New("invalid token buffer")
	}
	for len(ids) > 0 {
		id := binaryschema.LittleEndian.Uint32(ids)
		if int(id) >= d.vocab {
			return record, nil, fmt.Errorf("token %d outside vocabulary", id)
		}
		record.TokenIDs = append(record.TokenIDs, id)
		ids = ids[binaryschema.Uint32Bytes:]
	}
	stage.Shape = []int{d.vocab}
	if d.width != 0 {
		stage.Shape = []int{len(record.TokenIDs), d.width}
	}
	asset := filepath.Join(d.dir, stage.Asset)
	if err := fsatomic.Replace(path+".bin", asset); err != nil {
		return record, nil, err
	}
	id, err := artifact.IdentifyFile(artifact.KindFile, asset)
	if err != nil {
		return record, nil, err
	}
	stage.Sha256 = id.DigestHex()
	record.Stages = []parity.RecordStage{stage}
	values, err := stage.Load(d.dir, stage.Asset)
	return record, values, err
}
