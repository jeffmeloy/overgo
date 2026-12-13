package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/fsatomic"
	"overgo/internal/modelapi"
	"overgo/internal/pathidentity"
	"overgo/internal/runrecord"
)

// datasetKeepRequest names the dataset, the stored response whose reply is kept, and the reply as the person
// corrected it; without a correction the reply is kept as the server stored it.
type datasetKeepRequest struct {
	Name     string `json:"name"`
	Response string `json:"response"`
	Reply    string `json:"reply,omitzero"`
}

// keepExample answers POST /datasets/keep: the reply of a stored turn becomes one example of a conversation dataset
// the server holds under its datasets directory. The example is the conversation the server stored up to the reply,
// so the page sends no messages, and its file is named for the response it came from. A name no dataset holds makes
// a dataset of the one example; a name the server already holds takes one more file and registers again, a new
// version under the same name. No file a version lists is written again or removed, so a run that named an earlier
// version reads what it read before (trainingdata reads a version's own inventory and refuses a file whose bytes
// changed): a reply kept a second time with other words is a second example.
func (h *Handler) keepExample(response http.ResponseWriter, request *http.Request) {
	var body datasetKeepRequest
	if !h.decodeBoundedJSON(response, request, &body) || !requireLibraryStore(response, request, h.repository) {
		return
	}
	if h.config.LibraryIntake.DatasetRoot == "" {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "keeping an example needs the data root's datasets directory")
		return
	}
	body.Name = strings.TrimSpace(body.Name)
	if err := fsatomic.PathComponent(body.Name); err != nil {
		writeInvalidRequest(response, fmt.Errorf("dataset name %w", err))
		return
	}
	interaction, found, err := runrecord.ResolveInteraction(request.Context(), h.repository, body.Response)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "not_found", "response not found")
		return
	}
	if turn, running := h.inflight.lookup(body.Response); running {
		if _, done, _, _, _ := turn.snapshot(); !done {
			writeInvalidRequest(response, errors.New("this response is still running; keep its reply once it has ended"))
			return
		}
	}
	conversation, err := h.keptConversation(request.Context(), interaction, body.Reply)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	h.keeping.Lock()
	defer h.keeping.Unlock()
	registered, file, err := keepInDataset(request.Context(), h.repository, h.config.LibraryIntake.DatasetRoot, body.Name, body.Response, conversation)
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "library_refused", err.Error())
		return
	}
	writeJSON(response, http.StatusOK, map[string]any{
		"name": body.Name, "response": body.Response, "file": file, "dataset": registered.Dataset, "commit": registered.Commit.String(),
		"files": registered.Files, "bytes": registered.Bytes, "changed": registered.Changed,
	})
}

// keptConversation is the conversation the server stored up to the response, ending in its reply as it stands or
// as corrected. A conversation dataset holds words: a turn that carries a picture, a sound or a tool's work is
// refused, and so is one that did not end in a reply.
func (h *Handler) keptConversation(ctx context.Context, interaction runrecord.Interaction, corrected string) (dataset.Conversation, error) {
	chain, err := conversationChain(ctx, h.repository, interaction, map[artifact.ID]runrecord.Interaction{})
	if err != nil {
		return dataset.Conversation{}, err
	}
	messages, err := chainMessages(ctx, h.repository, chain)
	if err != nil {
		return dataset.Conversation{}, err
	}
	conversation := dataset.Conversation{Messages: make([]dataset.ChatMessage, 0, len(messages))}
	for _, message := range messages {
		switch {
		case len(message.Media) != 0:
			return dataset.Conversation{}, errors.New("this conversation carries a picture or a sound, which a conversation dataset of words does not hold")
		case len(message.ToolCalls) != 0 || message.Role == string(modelapi.ChatRoleTool):
			return dataset.Conversation{}, errors.New("this conversation includes a tool's work, which a conversation dataset of words does not hold")
		}
		conversation.Messages = append(conversation.Messages, dataset.ChatMessage{Role: message.Role, Content: message.Content})
	}
	last := len(messages) - 1
	if last < 0 || messages[last].Role != string(modelapi.ChatRoleAssistant) || messages[last].Response != interaction.Response {
		return dataset.Conversation{}, errors.New("this response did not end in a reply, so there is none to keep")
	}
	if strings.TrimSpace(corrected) != "" {
		conversation.Messages[last].Content = corrected
	}
	if strings.TrimSpace(conversation.Messages[last].Content) == "" {
		return dataset.Conversation{}, errors.New("the reply is empty; correct it to keep it")
	}
	return conversation, nil
}

// keepsExamples reports whether the catalog's row is a dataset the server keeps examples in: a directory of JSON
// files under its own datasets directory, a generation an import, a draft or a kept reply published there
// (dataset.PublishGeneration) or the dataset's folder itself, as a kept reply made one before generations. A dataset
// registered from another place is its owner's, and a kept reply is not written there.
func keepsExamples(root string, row dataset.CatalogCoverageEntry) bool {
	// The name must be one path element: its folder is a child of root.
	if root == "" || row.Location == "" || row.Entry.Modality != dataset.ModalityStructured || !slices.Equal(row.Entry.Formats, []string{"json"}) ||
		filepath.Dir(filepath.Join(root, row.Entry.Name)) != filepath.Clean(root) || strings.ContainsAny(row.Entry.Name, "\x00\r\n") {
		return false
	}
	return slices.ContainsFunc([]string{row.Location, filepath.Dir(row.Location)}, func(held string) bool {
		same, err := pathidentity.Same(filepath.Join(root, row.Entry.Name), held)
		return err == nil && same
	})
}

// keepInDataset publishes the files of the version the dataset name resolves to, with the conversation as one more
// file, as the name's next generation under root, answering the registration and the file's name. The name is
// kept-, the response, and the first bytes of the content's digest, so the same words kept twice are one file, and
// the same generation again, and other words for the same response are another. Each version is its own directory,
// so no file a version lists is written again or removed.
func keepInDataset(ctx context.Context, repository artifact.Repository, root, name, response string, conversation dataset.Conversation) (dataset.RegisteredDataset, string, error) {
	data, err := json.Marshal(conversation)
	if err != nil {
		return dataset.RegisteredDataset{}, "", err
	}
	digest := sha256.Sum256(data)
	file := "kept-" + response + "-" + hex.EncodeToString(digest[:4]) + ".json"
	if err := fsatomic.PathComponent(file); err != nil {
		return dataset.RegisteredDataset{}, "", fmt.Errorf("response id %w", err)
	}
	coverage, err := dataset.InspectCatalog(ctx, repository)
	if err != nil {
		return dataset.RegisteredDataset{}, "", err
	}
	index := slices.IndexFunc(coverage.Entries, func(row dataset.CatalogCoverageEntry) bool { return row.Entry.Name == name })
	var earlier dataset.Inventory
	var from string
	if _, err := os.Stat(filepath.Join(root, name)); errors.Is(err, os.ErrNotExist) {
		// The name's folder is free. A dataset of that name registered from another place would be superseded by a
		// dataset of one example, so the name is refused.
		if index >= 0 {
			return dataset.RegisteredDataset{}, "", fmt.Errorf("dataset %s is registered from %s, outside this server's datasets directory; keep the reply under another name", name, coverage.Entries[index].Location)
		}
	} else if err != nil {
		return dataset.RegisteredDataset{}, "", err
	} else {
		if index < 0 || !keepsExamples(root, coverage.Entries[index]) {
			return dataset.RegisteredDataset{}, "", fmt.Errorf("%s is not a conversation dataset this server holds; keep the reply under another name", name)
		}
		row := coverage.Entries[index]
		if err := holdsConversations(row.Location); err != nil {
			return dataset.RegisteredDataset{}, "", fmt.Errorf("dataset %s: %w", name, err)
		}
		inventory, found, err := dataset.LoadInventory(ctx, repository, row.Entry.Inventory)
		if err == nil && !found {
			err = fmt.Errorf("dataset %s: its inventory is absent", name)
		}
		if err != nil {
			return dataset.RegisteredDataset{}, "", err
		}
		earlier, from = inventory, row.Location
	}
	registered, err := dataset.PublishGeneration(ctx, repository, name, root, dataset.ModalityStructured, func(stage string) error {
		for _, held := range earlier.Files {
			bytes, err := os.ReadFile(filepath.Join(from, filepath.FromSlash(held.Path)))
			if err != nil {
				return err
			}
			if err := os.WriteFile(filepath.Join(stage, filepath.FromSlash(held.Path)), bytes, keptFileMode); err != nil {
				return err
			}
		}
		return writeNewFile(filepath.Join(stage, file), data)
	})
	if err != nil {
		return dataset.RegisteredDataset{}, "", err
	}
	return registered, file, nil
}

// keptFileMode is the mode of a kept example's file, a dataset file any reader of the data root may read.
const keptFileMode = 0o644

// writeNewFile writes data to a path that holds no file. A file already there is left as it is when it holds the
// same bytes, the same words kept before, and is an error when it holds others.
func writeNewFile(path string, data []byte) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, keptFileMode)
	if errors.Is(err, os.ErrExist) {
		held, err := os.ReadFile(path)
		if err == nil && !slices.Equal(held, data) {
			err = fmt.Errorf("%s holds another example; nothing was written", filepath.Base(path))
		}
		return err
	}
	if err != nil {
		return err
	}
	_, err = file.Write(data)
	return errors.Join(err, file.Close())
}

// holdsConversations refuses a directory whose first JSON file is not a conversation, so an example is added only
// to examples of its own form: a folder of other JSON records is some other dataset.
func holdsConversations(directory string) error {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.EqualFold(filepath.Ext(entry.Name()), ".json") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(directory, entry.Name()))
		if err != nil {
			return err
		}
		var held dataset.Conversation
		if json.Unmarshal(data, &held) != nil || len(held.Messages) == 0 {
			return fmt.Errorf("%s is not a conversation, so the dataset is not one of conversations", entry.Name())
		}
		return nil
	}
	return errors.New("holds no JSON file")
}
