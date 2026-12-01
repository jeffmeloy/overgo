package main

import (
	"slices"
	"testing"
)

func TestSelectedPackages(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name      string
		requested []string
		want      []string
	}{
		{"all declared by default", nil, browserTestPackages},
		{"relative server package", []string{"./internal/server"}, []string{"overgo/internal/server"}},
		{"canonical and duplicate deduplicated", []string{"overgo/internal/webuilane", "./internal/webuilane/"}, []string{"overgo/internal/webuilane"}},
		{"multiple explicit packages", []string{"./internal/audioparity", "overgo/internal/server"}, []string{"overgo/internal/audioparity", "overgo/internal/server"}},
		{"unknown package rejected", []string{"./internal/plan"}, nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			got, err := selectedPackages(test.requested)
			if (err == nil) != (test.want != nil) || !slices.Equal(got, test.want) {
				t.Fatalf("packages=%v err=%v want=%v", got, err, test.want)
			}
		})
	}
}
