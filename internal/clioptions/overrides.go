package clioptions

import (
	"flag"
	"strings"
	"time"
)

// AddModeFlags registers successive groups of options until every possible
// flag in args is known. Help, unknown flags and ambiguous values take the
// full set. Parse still decides what the arguments mean and prints the full
// usage on errors. The result says whether the last group was needed.
func AddModeFlags(flags *flag.FlagSet, args []string, groups ...func(*flag.FlagSet)) bool {
	for _, arg := range args {
		if !strings.HasPrefix(arg, "-") {
			continue
		}
		name, _, _ := strings.Cut(strings.TrimPrefix(arg[1:], "-"), "=")
		for len(groups) > 0 && flags.Lookup(name) == nil {
			groups[0](flags)
			groups = groups[1:]
		}
	}
	if len(groups) == 0 {
		return true
	}
	usage := flags.Usage
	if usage == nil {
		for _, define := range groups {
			define(flags)
		}
		return true
	}
	flags.Usage = func() {
		flags.Usage = usage
		for _, define := range groups {
			define(flags)
		}
		usage()
	}
	return false
}

// IntOverride registers an unset integer override.
func IntOverride(flags *flag.FlagSet, name, usage string) *int {
	value := new(int)
	flags.IntVar(value, name, *value, usage)
	return value
}

// Int64Override registers an unset signed 64-bit override.
func Int64Override(flags *flag.FlagSet, name, usage string) *int64 {
	value := new(int64)
	flags.Int64Var(value, name, *value, usage)
	return value
}

// Float64Override registers an unset floating-point override.
func Float64Override(flags *flag.FlagSet, name, usage string) *float64 {
	value := new(float64)
	flags.Float64Var(value, name, *value, usage)
	return value
}

// BoolOverride registers an unset Boolean override.
func BoolOverride(flags *flag.FlagSet, name, usage string) *bool {
	value := new(bool)
	flags.BoolVar(value, name, *value, usage)
	return value
}

// DurationOverride registers an unset duration override.
func DurationOverride(flags *flag.FlagSet, name, usage string) *time.Duration {
	value := new(time.Duration)
	flags.DurationVar(value, name, *value, usage)
	return value
}

// Overrides records explicitly supplied command options.
type Overrides map[string]struct{}

// Has reports whether an option was explicit.
func (values Overrides) Has(name string) bool {
	_, found := values[name]
	return found
}

// ExplicitOverrides captures parsed options.
func ExplicitOverrides(flags *flag.FlagSet) Overrides {
	values := make(Overrides)
	flags.Visit(func(option *flag.Flag) { values[option.Name] = struct{}{} })
	return values
}

// ApplyDefault selects authority when the option is absent.
func ApplyDefault[T any](overrides Overrides, name string, destination *T, authority T) {
	if _, explicit := overrides[name]; !explicit {
		*destination = authority
	}
}
