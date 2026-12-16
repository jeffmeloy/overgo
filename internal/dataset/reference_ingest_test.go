package dataset

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
)

// dumpIngest holds the additional projections checked against the M1 recording.
type dumpIngest struct {
	referenceIngest
	occurrences []referenceOccurrence
	rows        map[string][]string
}

// dumpRow is one row of the canonical dump: its columns as canonical record JSON.
func dumpRow(columns map[string]any) string {
	encoded, err := artifact.EncodeRecordJSON(columns)
	if err != nil {
		panic(err)
	}
	return string(encoded.Bytes())
}

func ingestReferenceSources(dataRoot string, sources []PanelSource) (dumpIngest, error) {
	ingest := dumpIngest{rows: map[string][]string{}}
	add := func(table string, columns map[string]any) {
		ingest.rows[table] = append(ingest.rows[table], dumpRow(columns))
	}
	read, err := readSources(dataRoot, dataRoot, sources, func(source PanelSource, raw RawRecord, record ReferenceRecord, refused *RecordQuarantine) {
		if refused != nil {
			add("quarantine", map[string]any{"source": source.Path, "position": int64(raw.Position), "reason": refused.Reason, "detail": refused.Detail, "raw_hash": raw.Digest})
			return
		}
		ingest.occurrences = append(ingest.occurrences, referenceOccurrence{source, raw.Position, raw.Digest, record})
		add("occurrence", map[string]any{"source": source.Path, "position": int64(raw.Position), "conv_id": record.ID, "system": nullable(record.System), "raw_hash": raw.Digest, "tools": nullable(record.Tools)})
		for path, value := range record.Extras {
			add("record_extra", map[string]any{"source": source.Path, "position": int64(raw.Position), "path": path, "value": string(value.Bytes())})
		}
		for index, turn := range record.Turns {
			if turn.Kind == turnToolCall {
				add("occurrence_tool", map[string]any{"source": source.Path, "position": int64(raw.Position), "turn_idx": int64(index), "call_id": nullable(turn.SourceCallID), "payload": turn.PayloadText})
			}
		}
		for _, media := range record.Media {
			add("media", mediaRow(media))
		}
		for _, location := range record.Locations {
			add("media_location", map[string]any{"source": source.Path, "position": int64(raw.Position), "sha256": location.SHA256, "path": location.Path})
		}
	})
	if err != nil {
		return dumpIngest{}, err
	}
	ingest.referenceIngest = read
	for id, occurrences := range ingest.conversations {
		first, best := occurrences[0], ingest.primary(id)
		hasTools := best.record.Tools != nil || slices.ContainsFunc(first.record.Turns, func(turn ReferenceTurn) bool {
			return turn.Kind == turnToolCall || turn.Kind == turnToolResult
		})
		add("conversation", map[string]any{"id": id, "system": nullable(best.record.System), "primary_source": best.source.Path, "primary_position": int64(best.position),
			"n_turns": int64(len(first.record.Turns)), "tools": nullable(best.record.Tools), "has_tools": map[bool]int64{true: 1}[hasTools]})
		for index, turn := range first.record.Turns {
			row := map[string]any{"conv_id": id, "turn_idx": int64(index), "role": turn.Role, "kind": turn.Kind, "value": turn.Text,
				"tool_name": nullable(turn.ToolName), "tool_call_id": nullable(turn.ToolCallID), "payload": nil, "text_hash": nil}
			if payload := turn.Payload.Bytes(); payload != nil {
				row["payload"] = string(payload)
			}
			if turn.Kind == turnText {
				row["text_hash"] = turn.TextHash
			}
			add("message", row)
		}
	}
	for table, rows := range ingest.rows {
		slices.Sort(rows)
		ingest.rows[table] = slices.Compact(rows)
	}
	return ingest, nil
}

func mediaRow(media ReferenceMedia) map[string]any {
	row := map[string]any{"sha256": media.SHA256, "mime": media.MIME, "kind": media.Kind, "size": int64(media.Size), "complete": nil}
	if media.Complete != nil {
		row["complete"] = map[bool]int64{true: 1}[*media.Complete]
	}
	return row
}

// byteFile is one file reassembled from hex chunks: its bytes, the position of its first chunk and its chunks' sizes.
type byteFile struct {
	data          []byte
	firstPosition int
	chunkSizes    []int
}

// byteLayout is what writes a byte-chunks source again exactly (chunks.py layout): the bytes before the first record
// and after the last, a record's text around its hex, the gaps between records run-length coded, the chunk size and
// the hex case.
type byteLayout struct {
	ChunkSize    int64    `json:"chunk_size"`
	Gaps         [][2]any `json:"gaps"`
	HexCase      *string  `json:"hex_case"`
	Prefix       string   `json:"prefix"`
	RecordPrefix *string  `json:"record_prefix"`
	RecordSuffix *string  `json:"record_suffix"`
	Suffix       string   `json:"suffix"`
}

// byteSource is a reassembled byte-chunks source: its layout, record count, files and the records that do not fit the
// layout.
type byteSource struct {
	layout    byteLayout
	records   int
	files     []byteFile
	irregular []int
}

// byteChunkLimits are the byte-files stage's record bounds (chunks.py ByteFiles config_keys and Limits(limit, 8)).
var byteChunkLimits = RecordLimits{MaxRecordBytes: 1 << 20, MaxDepth: 8}

// chunkHex is the hex text of a chunk record: one message of the chunk role holding only the role and content keys. A
// record that is no JSON object holds none, as chunks.py reads it irregular; any other failure to read it is returned.
func chunkHex(raw []byte) (string, bool, error) {
	var record map[string]any
	if err := json.Unmarshal(raw, &record); err != nil {
		var syntax *json.SyntaxError
		var kind *json.UnmarshalTypeError
		if errors.As(err, &syntax) || errors.As(err, &kind) {
			return "", false, nil
		}
		return "", false, err
	}
	messages, _ := record["conversation"].([]any)
	if len(messages) != 1 {
		return "", false, nil
	}
	message, _ := messages[0].(map[string]any)
	value, isText := message["value"].(string)
	return value, isText && message["from"] == "human" && len(message) == 2, nil
}

// readByteChunks reassembles the files of a byte-chunks source (chunks.py read_chunks): a file starts at a chunk
// carrying a known signature, or after a chunk shorter than the first, and runs through the full chunks after it.
func readByteChunks(data []byte) (byteSource, error) {
	found := byteSource{layout: byteLayout{Gaps: [][2]any{}}}
	var current *byteFile
	chunkSize := -1
	finish := func() {
		if current != nil {
			found.files = append(found.files, *current)
			current = nil
		}
	}
	var previousEnd, firstStart int64 = -1, -1
	err := ReadRawRecords(bytes.NewReader(data), byteChunkLimits, func(record RawRecord) error {
		found.records++
		if firstStart < 0 {
			firstStart = record.Start
		} else {
			gap := hex.EncodeToString(data[previousEnd:record.Start])
			if last := len(found.layout.Gaps) - 1; last >= 0 && found.layout.Gaps[last][0] == gap {
				found.layout.Gaps[last][1] = found.layout.Gaps[last][1].(int64) + 1
			} else {
				found.layout.Gaps = append(found.layout.Gaps, [2]any{gap, int64(1)})
			}
		}
		previousEnd = record.End
		value, readable := "", false
		if record.Problem == "" {
			var err error
			if value, readable, err = chunkHex(record.Raw); err != nil {
				return err
			}
		}
		encoded := strings.Map(func(character rune) rune {
			return map[bool]rune{true: character, false: '?'}[character < utf8.RuneSelf]
		}, value)
		lower, upper := hexOfCase(encoded, "0123456789abcdef"), hexOfCase(encoded, "0123456789ABCDEF")
		if !readable || len(encoded)%2 != 0 || !lower && !upper {
			found.irregular = append(found.irregular, record.Position)
			return nil
		}
		hexCase := map[bool]string{true: "lower", false: "upper"}[lower]
		at := bytes.Index(record.Raw, []byte(`"`+encoded+`"`))
		prefix, suffix := hex.EncodeToString(record.Raw[:at+1]), hex.EncodeToString(record.Raw[at+1+len(encoded):])
		if found.layout.RecordPrefix == nil {
			found.layout.RecordPrefix, found.layout.RecordSuffix, found.layout.HexCase = &prefix, &suffix, &hexCase
		}
		if at < 0 || (prefix != *found.layout.RecordPrefix || suffix != *found.layout.RecordSuffix || hexCase != *found.layout.HexCase) && encoded != "" {
			found.irregular = append(found.irregular, record.Position)
		}
		chunk, _ := hex.DecodeString(value)
		if chunkSize < 0 {
			chunkSize = len(chunk)
		}
		ended := current != nil && current.chunkSizes[len(current.chunkSizes)-1] < chunkSize
		if current == nil || ended || sniffMedia(chunk) != "" {
			finish()
			current = &byteFile{firstPosition: record.Position}
		}
		current.data = append(current.data, chunk...)
		current.chunkSizes = append(current.chunkSizes, len(chunk))
		return nil
	})
	if err != nil {
		return byteSource{}, err
	}
	finish()
	if firstStart >= 0 {
		found.layout.Prefix = hex.EncodeToString(data[:firstStart])
		found.layout.Suffix = hex.EncodeToString(data[previousEnd:])
	} else {
		found.layout.Prefix = hex.EncodeToString(data)
	}
	found.layout.ChunkSize = int64(max(chunkSize, 0))
	for _, file := range found.files {
		if slices.ContainsFunc(file.chunkSizes, func(size int) bool { return int64(size) > found.layout.ChunkSize }) {
			found.irregular = append(found.irregular, file.firstPosition)
		}
	}
	slices.Sort(found.irregular)
	found.irregular = slices.Compact(found.irregular)
	return found, nil
}

// writeByteChunks writes a reproducible byte-chunks source again from its layout and files (chunks.py write_source).
func writeByteChunks(source byteSource) ([]byte, error) {
	if len(source.irregular) > 0 {
		return nil, fmt.Errorf("the source is not reproducible: records %v do not fit its layout", source.irregular)
	}
	decode := func(text string) []byte {
		decoded, _ := hex.DecodeString(text)
		return decoded
	}
	var gaps [][]byte
	for _, gap := range source.layout.Gaps {
		for range gap[1].(int64) {
			gaps = append(gaps, decode(gap[0].(string)))
		}
	}
	out := bytes.NewBuffer(decode(source.layout.Prefix))
	written, size := 0, int(source.layout.ChunkSize)
	for _, file := range source.files {
		for start := 0; start < len(file.data); start += size {
			if written > 0 {
				out.Write(gaps[written-1])
			}
			chunk := hex.EncodeToString(file.data[start:min(start+size, len(file.data))])
			if *source.layout.HexCase == "upper" {
				chunk = strings.ToUpper(chunk)
			}
			out.Write(decode(*source.layout.RecordPrefix))
			out.WriteString(chunk)
			out.Write(decode(*source.layout.RecordSuffix))
			written++
		}
	}
	out.Write(decode(source.layout.Suffix))
	return out.Bytes(), nil
}

// byteRows are a byte-chunks source's rows of the byte_source, byte_file and media tables.
func byteRows(path string, source byteSource) map[string][]string {
	layout, _ := json.Marshal(source.layout)
	canonical, _ := artifact.ParseRecordJSON(layout)
	encoded, _ := artifact.EncodeRecordJSON(canonical)
	truncated := 0
	rows := map[string][]string{}
	for index, file := range source.files {
		media := identifiedMedia(file.data)
		if media.MIME == "" {
			media.MIME, media.Kind = "application/octet-stream", "unknown"
		}
		if media.Complete != nil && !*media.Complete {
			truncated++
		}
		rows["media"] = append(rows["media"], dumpRow(mediaRow(media)))
		rows["byte_file"] = append(rows["byte_file"], dumpRow(map[string]any{"source": path, "file_idx": int64(index), "first_position": int64(file.firstPosition),
			"chunks": int64(len(file.chunkSizes)), "sha256": media.SHA256}))
	}
	rows["byte_source"] = []string{dumpRow(map[string]any{"source": path, "layout": string(encoded.Bytes()), "records": int64(source.records),
		"truncated": int64(truncated), "reproducible": map[bool]int64{true: 1}[len(source.irregular) == 0], "files": int64(len(source.files))})}
	for _, table := range slices.Collect(maps.Keys(rows)) {
		slices.Sort(rows[table])
	}
	return rows
}

func nullable[T any](value *T) any {
	if value == nil {
		return nil
	}
	return *value
}
