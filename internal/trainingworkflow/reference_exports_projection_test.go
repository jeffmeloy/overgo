package trainingworkflow

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataset"
)

// writeConversationShard writes each line of an openai_messages shard (export/sft.py) into directory as one
// conversation file the conversation reader reads, named by the shard and its line, zero-padded so the reader's file
// order is the shard's line order, and returns how many it wrote. A line that is not a messages record, a field it
// does not declare among them, is refused.
func writeConversationShard(directory, shard string, data []byte) (int, error) {
	lines := bytes.Split(bytes.TrimSuffix(data, []byte("\n")), []byte("\n"))
	width := len(strconv.Itoa(len(lines)))
	for index, line := range lines {
		decoder := json.NewDecoder(bytes.NewReader(line))
		decoder.DisallowUnknownFields()
		var conversation dataset.Conversation
		if err := decoder.Decode(&conversation); err != nil || len(conversation.Messages) == 0 {
			return 0, fmt.Errorf("training workflow: %s line %d is not a messages record: %w", shard, index+1, errors.Join(err, errors.New("no messages")))
		}
		name := fmt.Sprintf("%s-%0*d.json", shard, width, index+1)
		if err := os.WriteFile(filepath.Join(directory, name), line, clioptions.PrivateFileMode); err != nil {
			return 0, err
		}
	}
	return len(lines), nil
}

// conversationRow is one record of a conversation inventory registered as a dataset: the identity the materializer
// reads it by (dataset.RecordID of the dataset, its inventory asset and the record's index), the partition the
// conversation split admits it to, its group, and the conversation files it was rendered from.
type conversationRow struct {
	ID, Partition, Group string
	Sources              []string
}

// conversationRows binds each record of the inventory, registered as source, to its materializer identity and the
// partition conversationSplit, the split a run's objective publishes, admits it to, in inventory order.
func conversationRows(source artifact.ID, inventory conversationInventory) ([]conversationRow, error) {
	groups, err := conversationGroups(inventory.records)
	if err != nil {
		return nil, err
	}
	plan, _, err := conversationSplit(source, groups)
	if err != nil {
		return nil, err
	}
	partitions := map[string]string{}
	for _, membership := range plan.Memberships {
		for _, record := range membership.Records {
			partitions[record.ID] = membership.Partition
		}
	}
	rows := make([]conversationRow, len(inventory.records))
	for index := range rows {
		id := dataset.RecordID(source, dataset.InventoryAssetName, uint64(index))
		rows[index] = conversationRow{ID: id, Partition: partitions[id], Group: groups[index], Sources: inventory.sources[index]}
	}
	return rows, nil
}
