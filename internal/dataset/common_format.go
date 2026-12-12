package dataset

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
)

// The common chat formats a dataset arrives in -- alpaca {instruction, input,
// output}, ShareGPT {conversations: [{from, value}]} and OpenAI messages
// {messages: [{role, content}]} -- import through the reference's record
// reader (reference_mapping.go) into the OpenAI messages form, one
// conversation per record identity, which the store registers as a
// structured dataset.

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

// convertCommonFormat reads a JSON Lines file or a JSON array of records through the reference's bounded reader, each
// in the convention its anchor names (ReferenceSource with no convention), and returns each conversation once, in the
// order its first record stands, with the conventions it met in the order it met them. A record the reader
// quarantines, or one holding a tool or media turn the messages form cannot hold, refuses the file with its position
// and reason. It reads no media file: a media path names nothing under no media root.
func convertCommonFormat(source io.Reader) ([]Conversation, []string, error) {
	var reader ReferenceSource
	var conversations []Conversation
	var formats []string
	seen := map[string]bool{}
	err := ReadRawRecords(source, DefaultRecordLimits, func(raw RawRecord) error {
		record, err := reader.Read(raw)
		if err != nil {
			return fmt.Errorf("dataset: record at position %d: %w", raw.Position, err)
		}
		if !slices.Contains(formats, record.Convention) {
			formats = append(formats, record.Convention)
		}
		if seen[record.ID] {
			return nil
		}
		seen[record.ID] = true
		var conversation Conversation
		if record.System != nil {
			conversation.Messages = append(conversation.Messages, ChatMessage{Role: roleSystem, Content: *record.System})
		}
		for _, turn := range record.Turns {
			if turn.Kind != turnText {
				return fmt.Errorf("dataset: record at position %d holds a %s turn; the messages form holds text turns only", raw.Position, turn.Kind)
			}
			conversation.Messages = append(conversation.Messages, ChatMessage{Role: turn.Role, Content: turn.Text})
		}
		conversations = append(conversations, conversation)
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	if len(conversations) == 0 {
		return nil, nil, errors.New("dataset: the file holds no records")
	}
	return conversations, formats, nil
}

// byteOrderMark opens a UTF-8 file some editors save.
const byteOrderMark = "\ufeff"

// ImportCommonFormat converts a file in any of the common chat formats into
// a new directory under root, one conversation per JSON file named by its
// position, and registers the directory under name as a structured dataset.
// An existing directory is refused, never overwritten.
func ImportCommonFormat(ctx context.Context, repository artifact.Repository, name, source, root string) (RegisteredDataset, []string, error) {
	name = strings.TrimSpace(name)
	if err := fsatomic.PathComponent(name); err != nil {
		return RegisteredDataset{}, nil, fmt.Errorf("dataset: import name %w", err)
	}
	file, err := os.Open(source)
	if err != nil {
		return RegisteredDataset{}, nil, err
	}
	conversations, formats, err := convertCommonFormat(file)
	_ = file.Close()
	if err != nil {
		return RegisteredDataset{}, nil, err
	}
	directory, err := fsatomic.PublishDirectory(root, name, fsatomic.DirectoryMode, func(stage string) error {
		return writeConversations(stage, conversations)
	})
	if errors.Is(err, fs.ErrExist) {
		return RegisteredDataset{}, nil, fmt.Errorf("dataset: %s already exists; import under another name", filepath.Join(root, name))
	}
	if err != nil {
		return RegisteredDataset{}, nil, err
	}
	registered, err := RegisterDirectoryDatasetAs(ctx, repository, name, directory, ModalityStructured)
	if err != nil {
		return RegisteredDataset{}, nil, errors.Join(err, os.RemoveAll(directory))
	}
	return registered, formats, nil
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
