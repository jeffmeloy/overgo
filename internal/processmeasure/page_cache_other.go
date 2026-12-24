//go:build !linux

package processmeasure

// DropFromPageCache drops nothing off Linux, the one platform measured, and says of the file at path neither its size
// nor what is resident, so a caller records no drop.
func DropFromPageCache(string) (size, resident uint64, err error) { return 0, 0, nil }

// PageCacheResident reads nothing off Linux, and says of the file at path neither its size nor what is resident.
func PageCacheResident(string) (size, resident uint64, err error) { return 0, 0, nil }

// ReadIntoPageCache reads nothing off Linux, and says of the file at path neither its size nor what is resident.
func ReadIntoPageCache(string) (size, resident uint64, err error) { return 0, 0, nil }

// StoredEncoded reads nothing off Linux, and says of the file at path that none of it is stored encoded.
func StoredEncoded(string) (encoded uint64, err error) { return 0, nil }
