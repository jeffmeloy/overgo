package testutil

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"testing"

	"overgo/internal/testcheck"
)

// TorchTensor stores one float32 value of shape [1], either by itself
// or as the named weight in a protocol-2 state dictionary.
func TorchTensor(t testing.TB, name, value string) []byte {
	t.Helper()
	const tensor = "ctorch._utils\n_rebuild_tensor_v2\n((X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x01tQK\x00K\x01\x85K\x01\x85\x89)tR"
	metadata := tensor
	if name != "" {
		metadata = "}X" + string(binary.LittleEndian.AppendUint32(nil, uint32(len(name)))) + name + tensor + "s"
	}
	var encoded bytes.Buffer
	archive := zip.NewWriter(&encoded)
	for _, entry := range [][2]string{{"archive/data.pkl", "\x80\x02" + metadata + "."}, {"archive/data/0", value}} {
		writer := testcheck.Must(archive.CreateHeader(&zip.FileHeader{Name: entry[0], Method: zip.Store}))(t)
		_, err := writer.Write([]byte(entry[1]))
		testcheck.NoError(t, err)
	}
	testcheck.NoError(t, archive.Close())
	return encoded.Bytes()
}
