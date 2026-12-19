package dataset

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
)

// The common chat formats a dataset arrives in -- alpaca {instruction, input,
// output}, ShareGPT {conversations: [{from, value}]}, the old combine_sharegpt
// output {conversation: [{from, value}]} and OpenAI messages {messages: [{role,
// content}]} -- import through the reference's record reader
// (reference_mapping.go) into the OpenAI messages form, one conversation per
// record identity, which the store registers as a structured dataset. A record
// the form cannot hold is left out with its reason; the others import.

// ModalityStructured classes the JSON, CSV and Parquet records a dataset
// holds.
const ModalityStructured = "structured"

// ChatMessage is one turn of an imported conversation.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Conversation is one imported record in the OpenAI messages form.
type Conversation struct {
	Messages []ChatMessage `json:"messages"`
}

// RecordExclusion is a record an import left out: its position in the file, the reference's reason (a quarantine
// reason, or unsupported-kind for a record holding a turn the messages form cannot hold, the reference export's
// name for it) and the detail.
type RecordExclusion struct {
	Position int    `json:"position"`
	Reason   string `json:"reason"`
	Detail   string `json:"detail,omitempty"`
}

// CommonFormatImport is what an import read: the conventions it met, in the order it met them, and each record it
// left out, in file order.
type CommonFormatImport struct {
	Formats  []string          `json:"formats"`
	Excluded []RecordExclusion `json:"excluded,omitempty"`
}

// UnsupportedKind is the reference export's reason for a conversation its spec cannot render (export/sft.py).
const UnsupportedKind = "unsupported-kind"

// convertCommonFormat reads a JSON Lines file or a JSON array of records through the reference's bounded reader, each
// in the convention its anchor names (ReferenceSource with no convention), and returns each conversation once, in the
// order its first record stands, with what it read. A record the reader quarantines, or one holding a tool or media
// turn the messages form cannot hold, is left out with its position and reason, each repeat of it too; a file left
// with no conversation is refused, still saying what it read. It reads no media file: a media path names nothing under
// no media root.
func convertCommonFormat(source io.Reader) ([]Conversation, CommonFormatImport, error) {
	var reader ReferenceSource
	var conversations []Conversation
	var read CommonFormatImport
	seen := map[string]bool{}
	err := ReadRawRecords(source, DefaultRecordLimits, func(raw RawRecord) error {
		record, err := reader.Read(raw)
		if quarantine, isQuarantine := errors.AsType[*RecordQuarantine](err); isQuarantine {
			read.Excluded = append(read.Excluded, RecordExclusion{Position: raw.Position, Reason: quarantine.Reason, Detail: quarantine.Detail})
			return nil
		} else if err != nil {
			return fmt.Errorf("dataset: record at position %d: %w", raw.Position, err)
		}
		if !slices.Contains(read.Formats, record.Convention) {
			read.Formats = append(read.Formats, record.Convention)
		}
		if turn := slices.IndexFunc(record.Turns, func(turn ReferenceTurn) bool { return turn.Kind != TurnText }); turn >= 0 {
			read.Excluded = append(read.Excluded, RecordExclusion{Position: raw.Position, Reason: UnsupportedKind,
				Detail: fmt.Sprintf("turn %d is a %s turn; the messages form holds text turns only", turn, record.Turns[turn].Kind)})
			return nil
		}
		if seen[record.ID] {
			return nil
		}
		seen[record.ID] = true
		var conversation Conversation
		if record.System != nil {
			conversation.Messages = append(conversation.Messages, ChatMessage{Role: RoleSystem, Content: *record.System})
		}
		for _, turn := range record.Turns {
			conversation.Messages = append(conversation.Messages, ChatMessage{Role: turn.Role, Content: turn.Text})
		}
		conversations = append(conversations, conversation)
		return nil
	})
	if err != nil {
		return nil, CommonFormatImport{}, err
	}
	if len(conversations) == 0 {
		if len(read.Excluded) > 0 {
			first := read.Excluded[0]
			return nil, read, fmt.Errorf("dataset: the file holds no conversation: %d records left out, the first: record at position %d: %w",
				len(read.Excluded), first.Position, &RecordQuarantine{Reason: first.Reason, Detail: first.Detail})
		}
		return nil, CommonFormatImport{}, errors.New("dataset: the file holds no records")
	}
	return conversations, read, nil
}

// byteOrderMark opens a UTF-8 file some editors save.
const byteOrderMark = "\ufeff"

// ImportCommonFormat converts a file in any of the common chat formats into one generation of the structured
// dataset name under root (PublishGeneration), one conversation per JSON file named by its position, and says what it
// read and left out, also when it refuses a file that holds no conversation.
func ImportCommonFormat(ctx context.Context, repository artifact.Repository, name, source, root string) (RegisteredDataset, CommonFormatImport, error) {
	file, err := os.Open(dataroot.ReadPath(source))
	if err != nil {
		return RegisteredDataset{}, CommonFormatImport{}, err
	}
	conversations, read, err := convertCommonFormat(file)
	// The file was only read.
	_ = file.Close()
	if err != nil {
		return RegisteredDataset{}, read, err
	}
	registered, err := PublishGeneration(ctx, repository, strings.TrimSpace(name), root, ModalityStructured, func(stage string) error {
		return writeConversations(stage, conversations)
	})
	if err != nil {
		return RegisteredDataset{}, CommonFormatImport{}, err
	}
	return registered, read, nil
}

// writeConversations writes each conversation as its own JSON file in
// directory, the names padded to sort in record order.
func writeConversations(directory string, conversations []Conversation) error {
	width := len(strconv.Itoa(len(conversations)))
	for index, conversation := range conversations {
		data, err := json.Marshal(conversation)
		if err != nil {
			return err
		}
		file, err := os.Create(filepath.Join(directory, fmt.Sprintf("%0*d.json", width, index+1)))
		if err != nil {
			return err
		}
		_, err = file.Write(data)
		if err := errors.Join(err, file.Close()); err != nil {
			return err
		}
	}
	return nil
}
