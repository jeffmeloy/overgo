package curation

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math/big"
	"os"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/dataset"
	"overgo/internal/fsatomic"
)

// promptFraction defaults to retaining the original system prompts.
func (p FeedbackPolicy) promptFraction() (*big.Rat, error) {
	if p.ImprovedPromptFraction == "" {
		return new(big.Rat), nil
	}
	fraction, ok := new(big.Rat).SetString(p.ImprovedPromptFraction)
	if !ok || fraction.Sign() < 0 || fraction.Cmp(big.NewRat(1, 1)) > 0 {
		return nil, errors.New("dataset: improved prompt fraction must be between zero and one")
	}
	return fraction, nil
}

// sftRows renders only eligible fit conversations. The separate source
// list keeps the OpenAI messages wire intact while binding each line to
// an admitted conversation and its family.
func (run *nearRun) sftRows(ctx context.Context, table *phraseTable) error {
	result := table.Feedback
	share, err := result.Policy.promptFraction()
	if err != nil {
		return err
	}
	var rows, sources []string
	for _, record := range run.fitRecords {
		if err := ctx.Err(); err != nil {
			return err
		}
		id := record.ID
		conv := run.conversations[id]
		switch {
		case result.fully[id]:
			result.Excluded["fully-rewritten"]++
			continue
		case table.topics.representatives[id] != "" && table.topics.representatives[id] != id:
			result.Excluded["near-duplicate"]++
			continue
		case slices.ContainsFunc(conv.turns, func(turn nearTurn) bool { return turn.kind != dataset.TurnText }):
			result.Excluded["unsupported-kind"]++
			continue
		}
		var system string
		if conv.system != nil {
			system = *conv.system
		}
		if improved := result.improved[id]; improved != "" {
			use, err := artifact.HashChosen("improved-prompt", id, share)
			if err != nil {
				return err
			}
			if use {
				system = improved
				result.Prompts++
			}
		}
		var messages []any
		if system != "" {
			messages = append(messages, map[string]any{"role": "system", "content": system})
		}
		for i, turn := range conv.turns {
			text := turn.text
			if changed, ok := table.changes[id][i]; ok {
				text = changed
			}
			messages = append(messages, map[string]any{"role": turn.role, "content": text})
		}
		row := dumpRow(map[string]any{"messages": messages})
		rows = append(rows, row)
		sources = append(sources, dumpRow(map[string]any{"id": id, "group": record.Group, "sha256": artifact.SHA256Hex([]byte(row))}))
	}
	result.Conversations = len(rows)
	result.keep("sft", rows)
	result.keep("sft-records", sources)
	result.fully, result.improved = nil, nil
	return nil
}

// publishFit writes the immutable generation the panel will name. A
// report switches readers only after every file is present and verified.
// A cancelled attempt after the directory rename can reuse it unchanged.
func (p *Panel) publishFit(ctx context.Context, root string, sources []PanelSource) error {
	if p.Families == nil || p.Families.Phrases == nil || p.Families.Phrases.Feedback == nil {
		return errors.New("dataset: fit output requires bound feedback")
	}
	evidence := p.Families.Phrases.Feedback
	if evidence.files == nil || !p.Families.FitMembership.Valid() || !p.Input.Valid() || !p.Membership.Valid() {
		return errors.New("dataset: missing live fit projection")
	}
	files := map[string][]byte{}
	for _, key := range []string{"sft", "sft-records", "pairs", "unpaired", "rollouts"} {
		body, ok := evidence.files[key]
		if !ok || artifact.SHA256Hex(body) != evidence.Digests[key] {
			return fmt.Errorf("dataset: missing or changed %s projection", key)
		}
		files[key+".jsonl"] = body
	}
	header := canonicalJSON(map[string]any{"sources": sources, "families": p.Families, "development": p.Membership, "input": p.Input, "clean_version": p.CleanVersion})
	files["manifest.json"] = append(header, '\n')
	generation := artifact.SHA256Hex(files["manifest.json"])
	if err := ctx.Err(); err != nil {
		return err
	}
	_, err := fsatomic.PublishDirectory(root, generation, 0700, func(stage string) error {
		for name, body := range files {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := atomicfile.Write(filepath.Join(stage, name), body, 0600); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil && !errors.Is(err, fs.ErrExist) {
		return err
	}
	directory := filepath.Join(root, generation)
	info, err := os.Lstat(directory)
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode().Perm()&0077 != 0 {
		return errors.New("dataset: expected a private fit generation directory")
	}
	entries, err := os.ReadDir(directory)
	if err != nil {
		return err
	}
	if len(entries) != len(files) {
		return errors.New("dataset: fit generation has the wrong files")
	}
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		expected, ok := files[entry.Name()]
		if !ok || !entry.Type().IsRegular() {
			return fmt.Errorf("dataset: unexpected fit file %q", entry.Name())
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 || info.Size() != int64(len(expected)) {
			return fmt.Errorf("dataset: invalid size or permissions on fit file %q", entry.Name())
		}
		body, err := os.ReadFile(filepath.Join(directory, entry.Name()))
		if err != nil {
			return err
		}
		if !bytes.Equal(body, expected) {
			return fmt.Errorf("dataset: fit generation differs at %s", entry.Name())
		}
	}
	p.FitGeneration = generation
	return nil
}
