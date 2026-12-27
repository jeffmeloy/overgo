package trainingworkflow

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/strictjson"
	"overgo/internal/trainingdata"
)

// ExportReplay names one offline release and its independent manifest digests.
// Directory and Tokenizer are relative to the request. Manifests maps each
// export directory name to the SHA-256 of its manifest.json.
type ExportReplay struct {
	Directory string            `json:"directory"`
	Tokenizer string            `json:"tokenizer"`
	Manifests map[string]string `json:"manifests"`
	Template  exportTemplate    `json:"template"`
}

// exportReading counts source rows and the sequences each reader actually exposes.
// The mask digest binds the tokens and learned positions in reader order without exporting text.
type exportReading struct {
	Records int `json:"records"`
	// FamilyViews counts feedback rows by Overgo role. An external train label never admits a row to fit.
	FamilyViews map[string]int        `json:"family_views,omitempty"`
	Declined    map[declineReason]int `json:"declined,omitempty"`
	Sequences   int                   `json:"sequences"`
	Desirable   int                   `json:"desirable,omitempty"`
	Targets     int                   `json:"targets"`
	MaskDigest  string                `json:"mask_digest"`
}

type exportFile struct {
	File    string
	SHA256  string
	Records int
}

type exportManifest struct {
	Export, Generation, Evaluator string
	Files                         map[string]exportFile
	EvalFiles                     map[string]exportFile `json:"eval_files"`
	Split                         struct {
		Rule, Group string
		Seed        *uint64
		Partitions  map[string]uint64
	}
	rewardDefinition
}

// readExport reads every file under the single generation the pinned manifest
// names, including evaluation and alternate renderings. Only the declared
// partitions enter readers. The reference hashes sorted paths relative to the generation.
func readExport(root *os.Root, name, digest string) (exportManifest, map[string][]byte, error) {
	var manifest exportManifest
	data, err := root.ReadFile(filepath.Join(name, "manifest.json"))
	if err != nil {
		return manifest, nil, err
	}
	if artifact.SHA256Hex(data) != digest {
		return manifest, nil, errors.New("manifest digest differs")
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		return manifest, nil, err
	}
	if manifest.Export != name || !isExportDigest(manifest.Generation) || manifest.Split.Rule != "overgo-v1" || manifest.Split.Group != "split_family" || manifest.Split.Seed == nil {
		return manifest, nil, errors.New("expected a generation with an overgo-v1 split by family")
	}
	files := map[string]exportFile{}
	for held, group := range []map[string]exportFile{manifest.Files, manifest.EvalFiles} {
		for key, file := range group {
			path, ok := strings.CutPrefix(file.File, "generations/"+manifest.Generation+"/")
			if _, duplicate := files[path]; !ok || duplicate || !filepath.IsLocal(path) || filepath.ToSlash(filepath.Clean(path)) != path || strings.Contains(path, "\\") {
				return manifest, nil, fmt.Errorf("unexpected generation file %q", file.File)
			}
			expected := strings.TrimPrefix(name, "export-") + "/" + key + ".jsonl"
			if name == "export-sft" {
				expected = key + ".jsonl"
				if held != 0 {
					spec, source, _ := strings.Cut(key, "/")
					expected = spec + "/eval/" + source
				} else if strings.Contains(key, "/eval/") {
					return manifest, nil, fmt.Errorf("held-out file in %s", key)
				}
			} else if held != 0 {
				return manifest, nil, fmt.Errorf("unexpected evaluation file %s", key)
			}
			if expected != path {
				return manifest, nil, fmt.Errorf("%s: expected %s, found %s", key, expected, path)
			}
			files[path] = file
		}
	}
	contents := map[string][]byte{}
	var pairs []any
	for _, path := range slices.Sorted(maps.Keys(files)) {
		file := files[path]
		body, err := root.ReadFile(filepath.Join(name, file.File))
		if err != nil {
			return manifest, nil, err
		}
		if artifact.SHA256Hex(body) != file.SHA256 || bytes.Count(body, []byte("\n")) != file.Records || !bytes.HasSuffix(body, []byte("\n")) {
			return manifest, nil, fmt.Errorf("%s differs in digest or row count", path)
		}
		contents[path] = body
		pairs = append(pairs, []any{path, file.SHA256})
	}
	encoded, err := artifact.EncodeRecordJSON(pairs)
	if err != nil || artifact.SHA256Hex(encoded.Bytes()) != manifest.Generation {
		return manifest, nil, errors.Join(err, errors.New("generation differs from its file list"))
	}
	return manifest, contents, nil
}

// Read runs the four readers separately for each partition without creating
// a new split, registering a dataset or starting a training run.
func (request ExportReplay) Read(ctx context.Context, base string) (map[string]exportReading, error) {
	names := []string{"export-sft", "export-pairs", "export-unpaired", "export-rollouts"}
	if len(request.Manifests) != len(names) || slices.ContainsFunc(names, func(name string) bool { return !isExportDigest(request.Manifests[name]) }) {
		return nil, errors.New("training workflow: need the four export manifest digests")
	}
	if request.Directory == "" || request.Tokenizer == "" || !strings.Contains(request.Template.Message, "{role}") || !strings.Contains(request.Template.Message, "{content}") || request.Template.Generation == "" {
		return nil, errors.New("training workflow: missing export directory, tokenizer or template")
	}
	root, err := os.OpenRoot(filepath.Join(base, request.Directory))
	if err != nil {
		return nil, err
	}
	defer root.Close()
	tokens, err := loadTrainableTokenizer(filepath.Join(base, request.Tokenizer))
	if err != nil {
		return nil, err
	}
	results := map[string]exportReading{}
	var commonSplit map[string]uint64
	var seed uint64
	var partitions []artifact.HashPartition
	turns := map[string]string{}
	conversations := exportConversations{map[string]string{}, curation.NewOverlapIndex()}
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		manifest, files, err := readExport(root, name, request.Manifests[name])
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if name == "export-sft" {
			commonSplit = manifest.Split.Partitions
			seed = *manifest.Split.Seed
			for _, part := range []string{"train", "validation", "test"} {
				partitions = append(partitions, artifact.HashPartition{Name: part, Weight: manifest.Split.Partitions[part]})
			}
			if len(manifest.Split.Partitions) != len(partitions) || len(manifest.EvalFiles) == 0 {
				return nil, errors.New("export-sft: need train, validation, test and held-out files")
			}
			if _, err := artifact.SelectHashPartition(*manifest.Split.Seed, "", partitions); err != nil {
				return nil, err
			}
			for _, file := range manifest.EvalFiles {
				path := strings.TrimPrefix(file.File, "generations/"+manifest.Generation+"/")
				if !strings.HasPrefix(path, "openai_messages/eval/") {
					continue
				}
				for line := range bytes.Lines(files[path]) {
					if _, err := readExportConversation(line, conversations, dataset.UseEval); err != nil {
						return nil, fmt.Errorf("%s: %w", path, err)
					}
				}
			}
			if len(conversations.seen) == 0 {
				return nil, errors.New("export-sft: missing evaluation messages")
			}
		} else if seed != *manifest.Split.Seed || !maps.Equal(commonSplit, manifest.Split.Partitions) {
			return nil, fmt.Errorf("%s: split differs from export-sft", name)
		}
		if name == "export-rollouts" {
			_, id, err := manifest.evidence()
			if err != nil || id != manifest.Evaluator {
				return nil, errors.Join(err, errors.New("export-rollouts: wrong reward evaluator"))
			}
		}
		seen := map[string]bool{}
		for _, part := range partitions {
			kind := strings.TrimPrefix(name, "export-")
			if kind == "sft" {
				kind = "openai_messages"
			}
			path := kind + "/" + part.Name + ".jsonl"
			raw := files[path]
			if len(raw) == 0 {
				return nil, fmt.Errorf("%s: missing %s", name, path)
			}
			var reading exportReading
			if name == "export-sft" {
				reading, err = readConversations(raw, request.Template, tokens, conversations, part.Name)
			} else {
				var projection exportProjection
				switch name {
				case "export-pairs":
					rendered := files["pairs/"+part.Name+".rendered.jsonl"]
					if len(rendered) == 0 {
						return nil, fmt.Errorf("%s: missing rendered pairs", path)
					}
					projection, err = projectPairs(raw, rendered, request.Template, tokens.encode)
				case "export-unpaired":
					projection, err = projectUnpaired(raw, request.Template, tokens.encode)
				case "export-rollouts":
					projection, err = projectRollouts(raw, request.Template, tokens.encode, manifest.rewardDefinition)
				}
				if err == nil {
					err = projection.checkFamilies(part.Name, *manifest.Split.Seed, partitions, seen, turns)
				}
				if err == nil {
					reading, err = projection.readFeedback(ctx, name, tokens.encode)
				}
			}
			if err != nil {
				return nil, fmt.Errorf("%s/%s: %w", name, path, err)
			}
			results[name+"/"+part.Name] = reading
		}
	}
	return results, nil
}

// checkFamilies checks every row, including declines. Original and rewritten
// completions and rollouts of a turn must all address the same prompt.
func (projection exportProjection) checkFamilies(part string, seed uint64, partitions []artifact.HashPartition, seen map[string]bool, turns map[string]string) error {
	for _, record := range projection.records {
		if seen[record.ID] {
			return fmt.Errorf("duplicate export record %s", record.ID)
		}
		seen[record.ID] = true
		turn := record.ID
		if strings.HasSuffix(turn, ":original") || strings.HasSuffix(turn, ":deslop") {
			turn = turn[:strings.LastIndexByte(turn, ':')]
		}
		conversation, index, ok := strings.Cut(turn, ":")
		if !ok || !isExportDigest(conversation) || !isExportDigest(record.Group) || !isNatural(index) {
			return fmt.Errorf("invalid turn %q or family", record.ID)
		}
		assigned, err := artifact.SelectHashPartition(seed, record.Group, partitions)
		if err != nil {
			return err
		}
		if assigned != part {
			return fmt.Errorf("%s belongs in %s", record.ID, assigned)
		}
		if prior := turns[conversation]; prior != "" && prior != record.Group {
			return fmt.Errorf("%s changed family", record.ID)
		}
		turns[conversation] = record.Group
		if prior := turns[turn]; prior != "" && prior != record.ContextKey {
			return fmt.Errorf("%s changed context", record.ID)
		}
		turns[turn] = record.ContextKey
	}
	return nil
}

// maskCounter streams each sequence once. No text or token ids leave the reader.
type maskCounter struct {
	exportReading
	digest hash.Hash
}

func (counter *maskCounter) add(sequence trainingdata.PreferenceSequence) {
	counter.Sequences++
	for _, learn := range sequence.Completion {
		if learn {
			counter.Targets++
		}
	}
	if counter.digest == nil {
		counter.digest = sha256.New()
	}
	// Integer and boolean slices always encode, and a hash accepts the full write.
	_ = json.NewEncoder(counter.digest).Encode(sequence)
}

func (counter *maskCounter) result() (exportReading, error) {
	if counter.Sequences == 0 || counter.Targets == 0 {
		return exportReading{}, errors.New("reader exposed no learnable sequences")
	}
	counter.MaskDigest = fmt.Sprintf("%x", counter.digest.Sum(nil))
	return counter.exportReading, nil
}

// Only evaluation sources supply prose and prefix exclusions. Within and
// across the release partitions keep the whole-conversation duplicate check.
type exportConversations struct {
	seen map[string]string
	eval *curation.OverlapIndex
}

func readExportConversation(line []byte, conversations exportConversations, part string) (dataset.Conversation, error) {
	var doc dataset.Conversation
	if err := strictjson.DecodeBytes(line, &doc); err != nil {
		return doc, err
	}
	item, err := curation.ConversationItem(doc)
	if err != nil {
		return doc, err
	}
	if prior := conversations.seen[item.Digest()]; prior != "" {
		return doc, fmt.Errorf("repeats a conversation in %s", prior)
	}
	if part == dataset.UseEval {
		if err := conversations.eval.Add(part, item); err != nil {
			return doc, err
		}
	} else if hit := conversations.eval.Match(item); hit.Reference != "" {
		return doc, fmt.Errorf("%s overlap with a conversation in %s", hit.Kind, hit.Reference)
	}
	conversations.seen[item.Digest()] = part
	return doc, nil
}

// readConversations keeps the supplied split. Evaluation files are checked
// for overlap but are never rendered as training rows.
func readConversations(raw []byte, template exportTemplate, tokens trainableTokenizer, seen exportConversations, part string) (exportReading, error) {
	var counter maskCounter
	for line := range bytes.Lines(raw) {
		counter.Records++
		doc, err := readExportConversation(line, seen, part)
		if err != nil {
			return exportReading{}, fmt.Errorf("line %d: %w", counter.Records, err)
		}
		segments, err := segmentConversation(doc.Messages, template.renderer(), false)
		if err != nil {
			return exportReading{}, fmt.Errorf("line %d: %w", counter.Records, err)
		}
		ids, mask, err := encodeConversation(tokens, segments)
		if err != nil {
			return exportReading{}, fmt.Errorf("line %d: %w", counter.Records, err)
		}
		if _, err := nextTargets(ids[:min(len(ids), conversationWindow)], mask); err != nil {
			return exportReading{}, fmt.Errorf("line %d: %w", counter.Records, err)
		}
		counter.add(trainingdata.PreferenceSequence{Tokens: ids, Completion: mask})
	}
	return counter.result()
}

// readFeedback uses the same batches and token masks as a training step.
// A final KTO microbatch may wrap to the first record. Count each ID once.
func (projection exportProjection) readFeedback(ctx context.Context, name string, encode func(string) ([]int, error)) (exportReading, error) {
	var counter maskCounter
	counter.Records = projection.read
	counter.Declined = projection.declined
	counter.FamilyViews = map[string]int{}
	for _, record := range projection.records {
		view, err := dataset.FamilyView(record.Group)
		if err != nil {
			return exportReading{}, err
		}
		counter.FamilyViews[view]++
	}
	var kept int
	switch name {
	case "export-pairs":
		batches, _, _, _, err := preferenceBatchesResume(ctx, projection.lines, 0, encode, nil, nil)
		if err != nil {
			return exportReading{}, err
		}
		for _, batch := range batches {
			for _, pair := range batch.Pairs {
				counter.add(pair.Chosen)
				counter.add(pair.Rejected)
				kept++
			}
		}
	case "export-unpaired":
		data, err := unpairedBatchesResume(ctx, projection.lines, 0, encode, nil, nil)
		if err != nil {
			return exportReading{}, err
		}
		seen := map[string]bool{}
		for _, batch := range data.batches {
			for _, row := range batch.Examples {
				if seen[row.ID] {
					continue
				}
				seen[row.ID] = true
				if row.Desirable {
					counter.Desirable++
				}
				counter.add(row.Sequence)
				kept++
			}
		}
	case "export-rollouts":
		groups, _, _, _, _, err := groupedRolloutBatchesResume(ctx, projection.lines, 0, encode, nil)
		if err != nil {
			return exportReading{}, err
		}
		for _, group := range groups {
			kept++
			for _, row := range group.Rollouts {
				counter.add(row.Sequence)
			}
		}
	}
	for _, n := range projection.declined {
		kept += n
	}
	if kept != projection.read {
		return exportReading{}, fmt.Errorf("accounted for %d of %d input records", kept, projection.read)
	}
	return counter.result()
}
