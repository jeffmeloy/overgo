package model

import "overgo/internal/gguf"

type metadataField[T any] struct {
	key         string
	destination *T
}

func metadataDestination[T any](key string, destination *T) metadataField[T] {
	return metadataField[T]{key: key, destination: destination}
}

func optionalOr[T any](values map[string]gguf.Value, key string, valueType gguf.ValueType, fallback T) T {
	if value, ok := optional[T](values, key, valueType); ok {
		return value
	}
	return fallback
}

func readRequiredMetadataFields[T any](
	values map[string]gguf.Value,
	prefix string,
	valueType gguf.ValueType,
	fields ...metadataField[T],
) error {
	for _, field := range fields {
		value, err := required[T](values, prefix+field.key, valueType)
		if err != nil {
			return err
		}
		*field.destination = value
	}
	return nil
}

// MetadataString reads an optional string from a GGUF header or a detached catalog.
func MetadataString(file *gguf.File, key string) string {
	value, ok := modelMetadataValue(file, key)
	if !ok || value.Type != gguf.ValueTypeString {
		return ""
	}
	result, _ := value.Data.(string)
	return result
}

// MetadataFileType names the declared GGUF quantization, if present.
func MetadataFileType(file *gguf.File) string {
	value, ok := modelMetadataValue(file, "general.file_type")
	if !ok || value.Type != gguf.ValueTypeUint32 {
		return ""
	}
	fileType, ok := value.Data.(uint32)
	if !ok {
		return ""
	}
	return gguf.FileTypeName(fileType)
}

func modelMetadataValue(file *gguf.File, key string) (gguf.Value, bool) {
	if file == nil {
		return gguf.Value{}, false
	}
	if value, ok := file.MetadataValue(key); ok {
		return value, true
	}
	// Parsed GGUF files have index; linear fallback also makes detached
	// metadata snapshots and unit fixtures behave like parsed files
	for _, metadata := range file.Metadata {
		if metadata.Key == key {
			return metadata.Value, true
		}
	}
	return gguf.Value{}, false
}
