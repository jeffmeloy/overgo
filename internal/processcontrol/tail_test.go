package processcontrol

import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
)

// TestTailWriter proves the bounded writer retains only the last DiagnosticTailBytes across many writes and renders
// the same tail clioptions.Tail renders over the whole stream, so a supervised process's output is diagnosed without being held.
func TestTailWriter(t *testing.T) {
	writer := new(TailWriter)
	var whole strings.Builder
	for i := range 3 * DiagnosticTailBytes {
		chunk := []byte{byte('a' + i%26), byte('0' + i%10), '\n'}
		whole.Write(chunk)
		if _, err := writer.Write(chunk); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := writer.Tail(), "..."+whole.String()[whole.Len()-DiagnosticTailBytes:]; got != want {
		t.Fatalf("tail = %q, want %q", got, want)
	}
	if !strings.HasPrefix(writer.Tail(), "...") {
		t.Fatal("a truncated tail must mark the drop")
	}
	small := new(TailWriter)
	_, _ = small.Write([]byte("short"))
	if small.Tail() != "short" {
		t.Fatalf("an unbounded tail must not prefix: %q", small.Tail())
	}
}

// TestATailWriterIsSafeAcrossGoroutines holds the one keeper of a child's diagnostic output to what a child does to
// it: its stdout and stderr drain on goroutines of their own, each writing past the bound, while its tail is read as it
// runs; then it writes its error last, as FFmpeg does after pages of warnings. Under -race a writer without its lock
// fails here, and every whole record and the last line must be what it keeps, where a writer that kept the first bytes
// lost the error.
func TestATailWriterIsSafeAcrossGoroutines(t *testing.T) {
	writer := new(TailWriter)
	streams := []string{"stdout", "stderr"}
	record := func(stream string, i int) string { return fmt.Sprintf("%s %06d\n", stream, i) }
	written := DiagnosticTailBytes/len(record(streams[0], 0)) + 1
	start, drained := make(chan struct{}), make(chan struct{})
	var drains sync.WaitGroup
	for _, stream := range streams {
		drains.Go(func() {
			<-start
			for i := range written {
				_, _ = writer.Write([]byte(record(stream, i)))
			}
		})
	}
	read := make(chan string)
	go func() {
		<-start
		var last string
		for {
			select {
			case <-drained:
				read <- last
				return
			default:
				last = writer.Tail()
			}
		}
	}()
	close(start)
	drains.Wait()
	close(drained)
	if seen := <-read; len(seen) > DiagnosticTailBytes+len("...") {
		t.Errorf("a tail read while the child ran held %d bytes, past the %d-byte bound", len(seen), DiagnosticTailBytes)
	}
	const failure = "Conversion failed!"
	_, _ = writer.Write([]byte(failure + "\n"))
	kept := writer.Tail()
	if !strings.HasSuffix(kept, failure+"\n") {
		t.Fatalf("the tail lost the child's last line %q: it ends %q", failure, kept[max(len(kept)-40, 0):])
	}
	if !strings.HasPrefix(kept, "...") || len(kept) > DiagnosticTailBytes+len("...") {
		t.Fatalf("the tail kept %d bytes (dropped marked: %v), want the newest %d", len(kept), strings.HasPrefix(kept, "..."), DiagnosticTailBytes)
	}
	var records []string
	for _, stream := range streams {
		for i := range written {
			records = append(records, strings.TrimSuffix(record(stream, i), "\n"))
		}
	}
	lines := strings.Split(strings.TrimSuffix(kept, "\n"), "\n")
	for _, line := range lines[1 : len(lines)-1] {
		if !slices.Contains(records, line) {
			t.Fatalf("the tail holds %q, no record either stream wrote whole", line)
		}
	}
}
