package cudnn

import (
	"errors"
	"testing"
)

// TestOnlyANotSupportedStatusIsARefusal holds result to the line between what the library does not do, whose caller
// keeps the path that needs no library, and a failure: only a status of CUDNN_STATUS_NOT_SUPPORTED's category is
// ErrUnsupported, so a parameter the library rejects or an allocation it cannot make is never taken for a shape it
// does not convolve.
func TestOnlyANotSupportedStatusIsARefusal(t *testing.T) {
	t.Parallel()
	if err := result("cudnnSucceeds", 0); err != nil {
		t.Fatalf("a success is %v", err)
	}
	for status, refused := range map[uintptr]bool{3000: true, 3001: true, 3999: true, 2000: false, 2002: false, 4000: false, 4001: false, 5000: false, 9: false} {
		if err := result("cudnnCall", status); err == nil || errors.Is(err, ErrUnsupported) != refused {
			t.Errorf("status %d is %v; want a failure that is ErrUnsupported %t", status, err, refused)
		}
	}
}
