package processcontrol

import "sync"

// DiagnosticTailBytes is the one bound of a child's diagnostic tail (TailWriter): it bounds command failure details
// while retaining enough output to identify the failing package and assertion, and a browser's, a server's and
// FFmpeg's tails keep it too, where each had a bound of its own.
const DiagnosticTailBytes = 2000

// TailWriter is the one keeper of a child process's diagnostic output: an io.Writer that retains only the last
// DiagnosticTailBytes written to it, so a supervised process whose output is reported only as a tail never holds its
// whole stream in memory, and the error a child writes last is what it keeps. Its zero value is ready, and it is safe
// across goroutines: a child's stdout and stderr drain on goroutines of their own, and its tail can be read while it
// runs. Tail renders the retained bytes exactly as clioptions.Tail renders a full string.
type TailWriter struct {
	mu       sync.Mutex
	buffer   []byte
	overflow bool
}

// Write appends data, keeping only the last DiagnosticTailBytes.
func (w *TailWriter) Write(data []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if len(data) >= DiagnosticTailBytes {
		w.overflow = w.overflow || len(w.buffer) != 0 || len(data) > DiagnosticTailBytes
		w.buffer = append(w.buffer[:0], data[len(data)-DiagnosticTailBytes:]...)
		return len(data), nil
	}
	if dropped := len(w.buffer) + len(data) - DiagnosticTailBytes; dropped > 0 {
		w.buffer = append(w.buffer[:0], w.buffer[dropped:]...)
		w.overflow = true
	}
	w.buffer = append(w.buffer, data...)
	return len(data), nil
}

// Tail renders the retained bytes, prefixed with an ellipsis once anything was dropped, matching clioptions.Tail over
// the whole stream.
func (w *TailWriter) Tail() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.overflow {
		return "..." + string(w.buffer)
	}
	return string(w.buffer)
}
