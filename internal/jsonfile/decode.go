//overgo:runtime-inputs caller

// Package jsonfile decodes complete JSON files.
package jsonfile

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"

	"overgo/internal/atomicfile"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/strictjson"
)

func Decode(path string, destination any) error {
	return decode(path, destination, json.Unmarshal)
}

// DecodeKept decodes the record kept at path into destination and says whether one is kept: none is no error, and any
// other failure to read or decode it is, so no reader takes a record it cannot read for an empty one and no writer
// writes over it (SQA-685: an unreadable test_passes.json read as empty, and the next result kept wiped 6,385 entries).
func DecodeKept(path string, destination any) (kept bool, err error) {
	switch err := Decode(path, destination); {
	case errors.Is(err, fs.ErrNotExist):
		return false, nil
	case err != nil:
		return false, fmt.Errorf("the record %s cannot be read: %w", path, err)
	}
	return true, nil
}

// DecodeStrict decodes the file at path into destination, refusing a field destination does not name.
func DecodeStrict(path string, destination any) error {
	return decode(path, destination, strictjson.DecodeBytes)
}

func decode(path string, destination any, decode func([]byte, any) error) error {
	data, err := os.ReadFile(readnotes.Path(path))
	if err != nil {
		return err
	}
	return decode(data, destination)
}

func Write(path string, source any, mode fs.FileMode) error {
	data, err := json.MarshalIndent(source, "", "  ")
	if err != nil {
		return err
	}
	return atomicfile.Write(path, append(data, '\n'), mode)
}

// WriteCompact writes source to path as Write does, without indentation, for a record read by machines whose layout
// would be most of it: test_reach.json's indices, each on a line of its own, had been 5.6 of its 9.1 MB (SQA-761).
func WriteCompact(path string, source any, mode fs.FileMode) error {
	data, err := json.Marshal(source)
	if err != nil {
		return err
	}
	return atomicfile.Write(path, append(data, '\n'), mode)
}
