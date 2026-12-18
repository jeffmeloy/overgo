package safetensors

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"overgo/internal/fsatomic"
)

const (
	// streamCopyBufferBytes matches io.Copy's 32 KiB default for tensor writes.
	// Reconsider with matched I/O measurements and the planner/executor residency contract.
	streamCopyBufferBytes                  = 32 << 10
	streamStagingSuffix                    = ".partial"
	streamArtifactName                     = "artifact"
	streamResumeName                       = "resume.json"
	streamSingleShardName                  = "model.safetensors"
	streamIndexName                        = "model.safetensors.index.json"
	streamIndexSizeKey                     = "total_size"
	privateStreamDirectoryMode os.FileMode = 0o700
	privateStreamFileMode      os.FileMode = 0o600
)

var ignoredExistingFileMode os.FileMode

type streamTensorSpec struct {
	Name  string   `json:"name"`
	DType string   `json:"dtype"`
	Shape []uint64 `json:"shape"`
}

type streamShardSpec struct {
	Name    string             `json:"name"`
	Tensors []streamTensorSpec `json:"tensors"`
}

type streamPlan struct {
	Shards   []streamShardSpec `json:"shards"`
	Metadata map[string]string `json:"metadata,omitempty"`
	Binding  string            `json:"binding,omitempty"`
}

// StreamingTensorSpec declares one tensor whose extent is derived from dtype
// and shape before any output file is created.
type StreamingTensorSpec struct {
	Name  string
	DType string
	Shape []uint64
}

// StreamingShardSpec declares one deterministic output shard.
type StreamingShardSpec struct {
	Name    string
	Tensors []StreamingTensorSpec
}

// StreamingPlan declares the complete immutable output catalog.
type StreamingPlan struct {
	Shards   []StreamingShardSpec
	Metadata map[string]string
	// Binding names what the output is computed from, which the catalog does not say.
	//   - it joins the plan's identity, so a stage left under another binding is refused
	//   - it joins no output file, so plans that differ only in it publish the same bytes
	Binding string
}

// DigestShards names the bytes of opened shards as one digest, for a plan to be bound to them.
//   - digest = each shard's name, size and digest, in the order given
//   - Source.ShardDigests gives a source's shards in name order, so the bytes of one source have one name
//   - a hash never fails a write, so no write is checked.
func DigestShards(digests []ShardDigest) string {
	hash := sha256.New()
	for _, shard := range digests {
		_ = binary.Write(hash, binary.LittleEndian, []uint64{uint64(len(shard.Name)), shard.Size})
		_, _ = io.WriteString(hash, shard.Name)
		_, _ = hash.Write(shard.Digest[:])
	}
	return hex.EncodeToString(hash.Sum(nil))
}

// StreamingWriter stages exact tensor extents and atomically publishes the
// completed Safetensors directory. A new writer resumes only the same plan.
type StreamingWriter struct {
	inner *streamWriter
}

// NewStreamingWriter compiles a complete output catalog before creating its
// private staging directory.
func NewStreamingWriter(destination string, plan StreamingPlan) (*StreamingWriter, error) {
	internal := streamPlan{Metadata: plan.Metadata, Binding: plan.Binding, Shards: make([]streamShardSpec, len(plan.Shards))}
	for shardIndex, shard := range plan.Shards {
		internal.Shards[shardIndex].Name = shard.Name
		internal.Shards[shardIndex].Tensors = make([]streamTensorSpec, len(shard.Tensors))
		for tensorIndex, spec := range shard.Tensors {
			internal.Shards[shardIndex].Tensors[tensorIndex] = streamTensorSpec{
				Name: spec.Name, DType: spec.DType, Shape: slices.Clone(spec.Shape),
			}
		}
	}
	writer, err := newStreamWriter(destination, internal)
	if err != nil {
		return nil, err
	}
	return &StreamingWriter{inner: writer}, nil
}

// StreamingBufferBytes bounds a tensor write's temporary payload buffer.
// The 32 KiB ceiling matches Go io.Copy's default transfer chunk.
// Reconsider the ceiling only with matched I/O measurements and update residency callers with it.
func StreamingBufferBytes(payloadBytes uint64) uint64 {
	return max(1, min(payloadBytes, streamCopyBufferBytes))
}

// WriteTensor streams exactly payloadBytes into the planned tensor extent.
func (writer *StreamingWriter) WriteTensor(name string, payloadBytes uint64, payload io.Reader) error {
	if writer == nil {
		return errors.New("safetensors: streaming writer is absent")
	}
	return writer.inner.writeTensor(name, payloadBytes, payload)
}

// Completed reports whether resume evidence already sealed name in staging.
func (writer *StreamingWriter) Completed(name string) bool {
	if writer == nil || writer.inner == nil {
		return false
	}
	_, completed := writer.inner.completed[name]
	return completed
}

// Finalize publishes the complete output directory with one rename.
func (writer *StreamingWriter) Finalize() error {
	if writer == nil {
		return errors.New("safetensors: streaming writer is absent")
	}
	return writer.inner.finalize()
}

type streamResume struct {
	Plan      string   `json:"plan"`
	Completed []string `json:"completed"`
}

type streamTensorLocation struct {
	shard  string
	offset int64
	bytes  uint64
}

type streamShardLayout struct {
	spec        streamShardSpec
	header      []byte
	payloadSize uint64
	fileSize    int64
}

type streamWriter struct {
	destination string
	staging     string
	plan        streamPlan
	planID      string
	locations   map[string]streamTensorLocation
	completed   map[string]struct{}
}

func newStreamWriter(destination string, plan streamPlan) (*streamWriter, error) {
	if strings.TrimSpace(destination) == "" {
		return nil, errors.New("safetensors: streaming destination is empty")
	}
	canonical, layouts, locations, planID, err := compileStreamPlan(plan)
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(destination); err == nil {
		return nil, errors.New("safetensors: streaming destination already exists")
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	writer := &streamWriter{
		destination: destination, staging: destination + streamStagingSuffix,
		plan: canonical, planID: planID, locations: locations,
		completed: make(map[string]struct{}),
	}
	if _, err := os.Stat(writer.staging); err == nil {
		if err := writer.resume(layouts); err != nil {
			return nil, err
		}
		return writer, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if err := writer.initialize(layouts); err != nil {
		return nil, err
	}
	return writer, nil
}

func (writer *streamWriter) writeTensor(name string, payloadBytes uint64, payload io.Reader) error {
	if writer == nil || payload == nil {
		return errors.New("safetensors: streaming tensor source is absent")
	}
	location, found := writer.locations[name]
	if !found || payloadBytes != location.bytes {
		return fmt.Errorf("safetensors: streaming tensor %q extent differs", name)
	}
	if _, done := writer.completed[name]; done {
		return fmt.Errorf("safetensors: streaming tensor %q is already complete", name)
	}
	file, err := os.OpenFile(
		filepath.Join(writer.staging, streamArtifactName, location.shard),
		os.O_WRONLY,
		ignoredExistingFileMode,
	)
	if err != nil {
		return err
	}
	buffer := make([]byte, StreamingBufferBytes(payloadBytes))
	written, copyErr := io.CopyBuffer(io.NewOffsetWriter(file, location.offset), io.LimitReader(payload, int64(payloadBytes)), buffer)
	syncErr := file.Sync()
	closeErr := file.Close()
	if copyErr != nil || uint64(written) != payloadBytes || syncErr != nil || closeErr != nil {
		return errors.Join(errors.New("safetensors: streaming tensor write is incomplete"), copyErr, syncErr, closeErr)
	}
	writer.completed[name] = struct{}{}
	return writer.writeResume()
}

func (writer *streamWriter) finalize() error {
	if writer == nil || len(writer.completed) != len(writer.locations) {
		return errors.New("safetensors: streaming output is incomplete")
	}
	if len(writer.plan.Shards) > 1 {
		if err := writer.writeIndex(); err != nil {
			return err
		}
	}
	artifactDirectory := filepath.Join(writer.staging, streamArtifactName)
	if err := fsatomic.SyncDirectory(artifactDirectory); err != nil {
		return err
	}
	if err := os.Rename(artifactDirectory, writer.destination); err != nil {
		return fmt.Errorf("safetensors: publish streaming output: %w", err)
	}
	if err := os.Remove(filepath.Join(writer.staging, streamResumeName)); err != nil {
		return err
	}
	if err := os.Remove(writer.staging); err != nil {
		return err
	}
	return fsatomic.SyncDirectory(filepath.Dir(writer.destination))
}

func (writer *streamWriter) initialize(layouts []streamShardLayout) error {
	if err := os.Mkdir(writer.staging, privateStreamDirectoryMode); err != nil {
		return err
	}
	artifactDirectory := filepath.Join(writer.staging, streamArtifactName)
	if err := os.Mkdir(artifactDirectory, privateStreamDirectoryMode); err != nil {
		return err
	}
	for _, layout := range layouts {
		path := filepath.Join(artifactDirectory, layout.spec.Name)
		file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_RDWR, privateStreamFileMode)
		if err != nil {
			return err
		}
		err = writeHeader(file, layout.header)
		if err == nil {
			err = file.Truncate(layout.fileSize)
		}
		if err == nil {
			err = file.Sync()
		}
		closeErr := file.Close()
		if err != nil || closeErr != nil {
			return errors.Join(err, closeErr)
		}
	}
	return writer.writeResume()
}

func (writer *streamWriter) resume(layouts []streamShardLayout) error {
	data, err := os.ReadFile(filepath.Join(writer.staging, streamResumeName))
	if err != nil {
		return fmt.Errorf("safetensors: read streaming resume: %w", err)
	}
	var resume streamResume
	if err := json.Unmarshal(data, &resume); err != nil || resume.Plan != writer.planID {
		return errors.Join(errors.New("safetensors: streaming resume plan differs"), err)
	}
	for _, layout := range layouts {
		info, err := os.Stat(filepath.Join(writer.staging, streamArtifactName, layout.spec.Name))
		if err != nil || info.Size() != layout.fileSize {
			return errors.Join(errors.New("safetensors: streaming resume shard differs"), err)
		}
	}
	for _, name := range resume.Completed {
		if _, found := writer.locations[name]; !found {
			return errors.New("safetensors: streaming resume contains an unknown tensor")
		}
		if _, duplicate := writer.completed[name]; duplicate {
			return errors.New("safetensors: streaming resume contains a duplicate tensor")
		}
		writer.completed[name] = struct{}{}
	}
	return nil
}

func (writer *streamWriter) writeResume() error {
	names := make([]string, 0, len(writer.completed))
	for name := range writer.completed {
		names = append(names, name)
	}
	slices.Sort(names)
	data, err := json.Marshal(streamResume{Plan: writer.planID, Completed: names})
	if err != nil {
		return err
	}
	return replaceSyncedFile(filepath.Join(writer.staging, streamResumeName), data)
}

func (writer *streamWriter) writeIndex() error {
	weightMap := make(map[string]string, len(writer.locations))
	var total uint64
	for name, location := range writer.locations {
		weightMap[name] = location.shard
		var ok bool
		total, ok = addStreamBytes(total, location.bytes)
		if !ok {
			return errors.New("safetensors: streaming index extent overflows")
		}
	}
	index := struct {
		Metadata  map[string]uint64 `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}{Metadata: map[string]uint64{streamIndexSizeKey: total}, WeightMap: weightMap}
	data, err := json.Marshal(index)
	if err != nil {
		return err
	}
	return replaceSyncedFile(filepath.Join(writer.staging, streamArtifactName, streamIndexName), data)
}

func compileStreamPlan(plan streamPlan) (streamPlan, []streamShardLayout, map[string]streamTensorLocation, string, error) {
	canonical := cloneStreamPlan(plan)
	sort.Slice(canonical.Shards, func(left, right int) bool { return canonical.Shards[left].Name < canonical.Shards[right].Name })
	locations := make(map[string]streamTensorLocation)
	layouts := make([]streamShardLayout, len(canonical.Shards))
	for shardIndex := range canonical.Shards {
		shard := &canonical.Shards[shardIndex]
		if filepath.Base(shard.Name) != shard.Name || !strings.HasSuffix(strings.ToLower(shard.Name), ".safetensors") || len(shard.Tensors) == 0 {
			return streamPlan{}, nil, nil, "", errors.New("safetensors: invalid streaming shard")
		}
		if shardIndex > 0 && canonical.Shards[shardIndex-1].Name == shard.Name {
			return streamPlan{}, nil, nil, "", errors.New("safetensors: duplicate streaming shard")
		}
		sort.Slice(shard.Tensors, func(left, right int) bool { return shard.Tensors[left].Name < shard.Tensors[right].Name })
		header := make(map[string]json.RawMessage, len(shard.Tensors)+len(canonical.Metadata))
		if len(canonical.Metadata) != 0 {
			metadata, err := json.Marshal(canonical.Metadata)
			if err != nil {
				return streamPlan{}, nil, nil, "", err
			}
			header["__metadata__"] = metadata
		}
		var payloadOffset uint64
		for tensorIndex, spec := range shard.Tensors {
			if spec.Name == "" || spec.DType == "" ||
				tensorIndex > 0 && shard.Tensors[tensorIndex-1].Name == spec.Name {
				return streamPlan{}, nil, nil, "", errors.New("safetensors: invalid streaming tensor specification")
			}
			if _, duplicate := locations[spec.Name]; duplicate {
				return streamPlan{}, nil, nil, "", errors.New("safetensors: duplicate streaming tensor")
			}
			bytes, err := TensorBytes(spec.DType, spec.Shape)
			if err != nil {
				return streamPlan{}, nil, nil, "", err
			}
			end, ok := addStreamBytes(payloadOffset, bytes)
			if !ok {
				return streamPlan{}, nil, nil, "", errors.New("safetensors: streaming shard extent overflows")
			}
			entry, err := json.Marshal(tensorHeader{DType: spec.DType, Shape: spec.Shape, DataOffsets: []uint64{payloadOffset, end}})
			if err != nil {
				return streamPlan{}, nil, nil, "", err
			}
			header[spec.Name] = entry
			if payloadOffset > math.MaxInt64 {
				return streamPlan{}, nil, nil, "", errors.New("safetensors: streaming tensor offset exceeds host limits")
			}
			locations[spec.Name] = streamTensorLocation{shard: shard.Name, offset: int64(payloadOffset), bytes: bytes}
			payloadOffset = end
		}
		headerBytes, err := paddedStreamHeader(header)
		if err != nil {
			return streamPlan{}, nil, nil, "", err
		}
		payloadStart := int64(len(headerBytes))
		if payloadStart > math.MaxInt64-int64(headerLengthPrefixBytes()) {
			return streamPlan{}, nil, nil, "", errors.New("safetensors: streaming header exceeds host offsets")
		}
		payloadStart += int64(headerLengthPrefixBytes())
		if payloadOffset > math.MaxInt64 || payloadStart > math.MaxInt64-int64(payloadOffset) {
			return streamPlan{}, nil, nil, "", errors.New("safetensors: streaming file exceeds host offsets")
		}
		for _, spec := range shard.Tensors {
			location := locations[spec.Name]
			location.offset += payloadStart
			locations[spec.Name] = location
		}
		layouts[shardIndex] = streamShardLayout{
			spec: *shard, header: headerBytes, payloadSize: payloadOffset,
			fileSize: payloadStart + int64(payloadOffset),
		}
	}
	if len(layouts) == 0 || len(locations) == 0 {
		return streamPlan{}, nil, nil, "", errors.New("safetensors: streaming plan is empty")
	}
	planBytes, err := json.Marshal(canonical)
	if err != nil {
		return streamPlan{}, nil, nil, "", err
	}
	digest := sha256.Sum256(planBytes)
	return canonical, layouts, locations, hex.EncodeToString(digest[:]), nil
}

func paddedStreamHeader(header map[string]json.RawMessage) ([]byte, error) {
	data, err := json.Marshal(header)
	if err != nil {
		return nil, err
	}
	return padHeaderBytes(data), nil
}

func replaceSyncedFile(path string, data []byte) error {
	temporary := path + streamStagingSuffix
	file, err := os.OpenFile(temporary, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, privateStreamFileMode)
	if err != nil {
		return err
	}
	if _, err = file.Write(data); err == nil {
		err = file.Sync()
	}
	closeErr := file.Close()
	if err != nil || closeErr != nil {
		return errors.Join(err, closeErr)
	}
	return fsatomic.Replace(temporary, path)
}

func cloneStreamPlan(plan streamPlan) streamPlan {
	metadata := plan.Metadata
	plan.Shards = slices.Clone(plan.Shards)
	for index := range plan.Shards {
		plan.Shards[index].Tensors = slices.Clone(plan.Shards[index].Tensors)
		for tensorIndex := range plan.Shards[index].Tensors {
			// A scalar's shape is the empty JSON array, even for a nil input.
			tensor := &plan.Shards[index].Tensors[tensorIndex]
			tensor.Shape = append([]uint64{}, tensor.Shape...)
		}
	}
	plan.Metadata = make(map[string]string, len(metadata))
	maps.Copy(plan.Metadata, metadata)
	return plan
}

func addStreamBytes(left, right uint64) (uint64, bool) {
	if left > math.MaxUint64-right {
		var zero uint64
		return zero, false
	}
	return left + right, true
}
