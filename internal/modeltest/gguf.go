package modeltest

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"sync"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// architectureModels names, for each architecture a structural test exercises through GGUF, the smallest GGUF of it
// the data root holds, by its path under the models or checkpoints root (Directory): the live store's registrations
// had chosen it, the smallest registered file declaring the architecture.
var architectureModels = map[string]string{
	"llama":  "overgo-hfconvert/Carbon-500M-f16.gguf",
	"qwen2":  "overgo-hfconvert/Qwen2.5-0.5B-f16.gguf",
	"qwen35": "bonzai/Bonsai-27B-Q1_0.gguf",
}

// GGUF returns the GGUF named for the architecture (architectureModels), held to its header declaring it: a test names
// the architecture it exercises, and only that file is read. An architecture no file is named for, or a file that
// declares another, fails the test.
func GGUF(t testing.TB, architecture string) string {
	t.Helper()
	name, named := architectureModels[architecture]
	if !named {
		t.Fatalf("no GGUF is named for the architecture %s", architecture)
	}
	path := Directory(t, name)
	declared, err := declaredArchitecture(path)
	testcheck.NoError(t, err)
	if declared != architecture {
		t.Fatalf("%s declares the architecture %q, not %s", path, declared, architecture)
	}
	return path
}

var (
	architecturesMutex sync.Mutex
	architecturesRead  = map[string]string{}
)

// architectureKey names the metadata entry a GGUF declares its architecture
// in; maxKeyBytes bounds the header strings the fast read accepts.
const (
	architectureKey = "general.architecture"
	maxKeyBytes     = 256
)

// declaredArchitecture reads a GGUF header's architecture once per process;
// a header that cannot be read is an error, read again by a later call.
func declaredArchitecture(path string) (string, error) {
	architecturesMutex.Lock()
	defer architecturesMutex.Unlock()
	if architecture, read := architecturesRead[path]; read {
		return architecture, nil
	}
	architecture, found, err := leadingArchitecture(path)
	if err != nil {
		return "", err
	}
	if !found {
		file, err := gguf.Open(path)
		if err != nil {
			return "", err
		}
		if value, found := file.MetadataValue(architectureKey); found {
			architecture, _ = value.Data.(string)
		}
		if err := file.Close(); err != nil {
			return "", err
		}
	}
	architecturesRead[path] = architecture
	return architecture, nil
}

// leadingArchitecture reads the architecture when it is the header's first
// metadata entry, as converters write it: a few bytes of the file rather
// than a whole header whose vocabulary arrays take seconds to parse. A header
// that does not lead with it, or a file shorter than its header, names none
// here, and the whole parse reads it; a file that cannot be read is an error.
func leadingArchitecture(path string) (string, bool, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", false, err
	}
	defer file.Close()
	reader := bufio.NewReader(file)
	var header struct {
		Magic             [len(gguf.Magic)]byte
		Version           uint32
		Tensors, Metadata uint64
	}
	if err := binary.Read(reader, binary.LittleEndian, &header); err != nil {
		return "", false, shortHeader(err)
	}
	if string(header.Magic[:]) != gguf.Magic || header.Metadata == 0 {
		return "", false, nil
	}
	key, ok, err := headerString(reader)
	if err != nil || !ok || key != architectureKey {
		return "", false, err
	}
	var valueType gguf.ValueType
	if err := binary.Read(reader, binary.LittleEndian, &valueType); err != nil {
		return "", false, shortHeader(err)
	}
	if valueType != gguf.ValueTypeString {
		return "", false, nil
	}
	return headerString(reader)
}

// headerString reads one length-prefixed GGUF string: none for one longer than a key is, or past the file's end.
func headerString(reader io.Reader) (string, bool, error) {
	var length uint64
	if err := binary.Read(reader, binary.LittleEndian, &length); err != nil {
		return "", false, shortHeader(err)
	}
	if length > maxKeyBytes {
		return "", false, nil
	}
	data := make([]byte, length)
	if _, err := io.ReadFull(reader, data); err != nil {
		return "", false, shortHeader(err)
	}
	return string(data), true, nil
}

// shortHeader is a header read's failure: the file's end before the header's is none, which the whole parse reports;
// any other is the file's.
func shortHeader(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return nil
	}
	return err
}
