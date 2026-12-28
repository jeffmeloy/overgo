package jinja

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

func registerBuiltinFilters(e *Env) {
	e.filters["default"] = filterDefault
	e.filters["d"] = filterDefault
	e.filters["length"] = filterLength
	e.filters["count"] = filterLength
	e.filters["list"] = filterList
	e.filters["trim"] = filterTrim
	e.filters["upper"] = filterUpper
	e.filters["lower"] = filterLower
	e.filters["safe"] = filterSafe
	e.filters["string"] = filterString
	e.filters["dictsort"] = filterDictsort
	e.filters["sort"] = filterSort
	e.filters["unique"] = func(in any, args []any, kwargs map[string]any) (any, error) {
		return stringKeys(in, args, kwargs, true)
	}
	e.filters["items"] = filterItems
	e.filters["min"] = filterMin
	e.filters["max"] = filterMax
	e.filters[mapFilter] = filterMap
	e.filters["tojson"] = filterToJSON
}

func filterDefault(in any, args []any, kwargs map[string]any) (any, error) {
	var def any
	if len(args) >= 1 {
		def = args[0]
	}
	boolean := false
	if len(args) >= 2 {
		boolean = truthy(args[1])
	} else if b, ok := kwargs["boolean"]; ok {
		boolean = truthy(b)
	}
	if in == nil {
		return def, nil
	}
	if boolean && !truthy(in) {
		return def, nil
	}
	return in, nil
}

func filterLength(in any, _ []any, _ map[string]any) (any, error) {
	return length(in), nil
}

func filterList(in any, _ []any, _ map[string]any) (any, error) {
	if s, ok := in.(string); ok {
		out := make([]any, 0, len(s))
		for _, r := range s {
			out = append(out, string(r))
		}
		return out, nil
	}
	entries := iterate(in)
	out := make([]any, len(entries))
	for i, e := range entries {
		out[i] = e.key
	}
	return out, nil
}

func filterTrim(in any, args []any, kwargs map[string]any) (any, error) {
	s, ok := in.(string)
	if !ok {
		return nil, fmt.Errorf("jinja: trim: %v is not a string", in)
	}
	var chars any
	if len(args) >= 1 {
		chars = args[0]
	} else if c, ok := kwargs["chars"]; ok {
		chars = c
	}
	if chars == nil {
		return strings.TrimSpace(s), nil
	}
	return strings.Trim(s, stringify(chars)), nil
}

func filterUpper(in any, _ []any, _ map[string]any) (any, error) {
	return strings.ToUpper(stringify(in)), nil
}

func filterLower(in any, _ []any, _ map[string]any) (any, error) {
	return strings.ToLower(stringify(in)), nil
}

func filterSafe(in any, _ []any, _ map[string]any) (any, error) {
	return in, nil
}

func filterString(in any, _ []any, _ map[string]any) (any, error) {
	return stringify(in), nil
}

// filterSort implements stable ordering by an integer attribute, used to
// restore tool results to call order before rendering a conversation.
func filterSort(in any, args []any, kwargs map[string]any) (any, error) {
	if _, byAttribute := kwargs["attribute"]; !byAttribute {
		return stringKeys(in, args, kwargs, false)
	}
	attr, ok := kwargs["attribute"].(string)
	values, list := in.([]any)
	if !ok || !list || len(args) != 0 || len(kwargs) != 1 {
		return nil, fmt.Errorf("jinja: sort requires a list and an integer attribute")
	}
	type item struct {
		key   int
		value any
	}
	entries := make([]item, len(values))
	for i, value := range values {
		key, found := getAttr(value, attr)
		if !found || !isInteger(key) {
			return nil, fmt.Errorf("jinja: sort item %d requires integer attribute %q", i, attr)
		}
		entries[i] = item{toInt(key), value}
	}
	slices.SortStableFunc(entries, func(a, b item) int {
		return cmp.Compare(a.key, b.key)
	})
	out := make([]any, len(entries))
	for i, entry := range entries {
		out[i] = entry.value
	}
	return out, nil
}

func filterDictsort(in any, _ []any, _ map[string]any) (any, error) {
	dl, ok := asDictLike(in)
	if !ok {
		return nil, fmt.Errorf("jinja: dictsort requires a mapping")
	}
	type kv struct {
		k string
		v any
	}
	var pairs []kv
	for _, k := range dl.keys() {
		v, _ := dl.lookup(k)
		pairs = append(pairs, kv{k, v})
	}
	slices.SortStableFunc(pairs, func(a, b kv) int {
		return strings.Compare(strings.ToLower(a.k), strings.ToLower(b.k))
	})
	out := make([]any, len(pairs))
	for i, p := range pairs {
		out[i] = []any{p.k, p.v}
	}
	return out, nil
}

func filterItems(in any, _ []any, _ map[string]any) (any, error) {
	if in == nil {
		return []any{}, nil
	}
	if isList(in) {
		return in, nil
	}
	dl, ok := asDictLike(in)
	if !ok {
		return nil, fmt.Errorf("jinja: items requires a mapping")
	}
	// A mapping's own order, as Python's items gives it; a Go map has none and
	// is read sorted.
	keys := dl.keys()
	out := make([]any, 0, len(keys))
	for _, k := range keys {
		v, _ := dl.lookup(k)
		out = append(out, []any{k, v})
	}
	return out, nil
}

func filterMin(in any, _ []any, _ map[string]any) (any, error) {
	return minMax(in, true), nil
}

func filterMax(in any, _ []any, _ map[string]any) (any, error) {
	return minMax(in, false), nil
}

func minMax(in any, wantMin bool) any {
	entries := iterate(in)
	if len(entries) == 0 {
		return ""
	}
	best := entries[0].key
	for _, e := range entries[1:] {
		v := e.key
		var less bool
		if isNumber(best) && isNumber(v) {
			less = toFloat(v) < toFloat(best)
		} else {
			less = strings.ToLower(stringify(v)) < strings.ToLower(stringify(best))
		}
		if wantMin == less {
			best = v
		}
	}
	return best
}

// filterMap is map with no filter named: each item's attribute, or the item.
// Given a filter's name the render runs that filter on each item itself
// (renderer.mapNamed), where what the filter builds is charged.
func filterMap(in any, _ []any, kwargs map[string]any) (any, error) {
	if in == nil {
		return []any{}, nil
	}
	entries := iterate(in)
	attr, _ := kwargs["attribute"]
	out := make([]any, 0, len(entries))
	for _, en := range entries {
		if attr != nil {
			v, _ := getAttr(en.key, stringify(attr))
			out = append(out, v)
		} else {
			out = append(out, en.key)
		}
	}
	return out, nil
}

// Names in a recipient list retain their first spelling. With case_sensitive
// set, Go's UTF-8 lexical order is the template's Unicode code point order.
func stringKeys(in any, args []any, kwargs map[string]any, unique bool) (any, error) {
	values, ok := in.([]any)
	sensitive, explicit := kwargs["case_sensitive"].(bool)
	if !ok || len(args) != 0 || len(kwargs) != 0 && (!explicit || len(kwargs) != 1) {
		return nil, fmt.Errorf("jinja: expected a string list and optional case_sensitive flag")
	}
	keys := make([]string, len(values))
	for i, v := range values {
		s, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("jinja: item %d is not a string", i)
		}
		if !sensitive {
			s = strings.ToLower(s)
		}
		keys[i] = s
	}
	order := make([]int, 0, len(values))
	seen := map[string]bool{}
	for i, key := range keys {
		if unique && seen[key] {
			continue
		}
		if unique {
			seen[key] = true
		}
		order = append(order, i)
	}
	if !unique {
		slices.SortStableFunc(order, func(i, j int) int { return strings.Compare(keys[i], keys[j]) })
	}
	out := make([]any, len(order))
	for i, j := range order {
		out[i] = values[j]
	}
	return out, nil
}

func planJoin(in any, args []any, kwargs map[string]any) (int, func() any, error) {
	values, ok := in.([]any)
	if !ok || len(args) > 1 || len(kwargs) != 0 {
		return 0, nil, fmt.Errorf("jinja: join expects a list and optional separator")
	}
	sep := ""
	if len(args) == 1 {
		sep = stringify(args[0])
	}
	parts := make([]string, len(values))
	n := scaled(max(0, len(values)-1), len(sep))
	for i, v := range values {
		parts[i] = stringify(v)
		if len(parts[i]) > math.MaxInt-n {
			return 0, nil, errLimit
		}
		n += len(parts[i])
	}
	return n, func() any { return strings.Join(parts, sep) }, nil
}

func planReplace(in any, args []any, kwargs map[string]any) (int, func() any, error) {
	if len(args) < replaceOperands || len(args) > replaceOperands+1 || len(kwargs) != 0 {
		return 0, nil, fmt.Errorf("jinja: replace expects old, new and optional count")
	}
	s, old, replacement := stringify(in), stringify(args[0]), stringify(args[1])
	count := strings.Count(s, old)
	if len(args) > replaceOperands {
		if limit := toInt(args[replaceOperands]); limit >= 0 {
			count = min(count, limit)
		}
	}
	kept := len(s) - count*len(old)
	added := scaled(count, len(replacement))
	if added > math.MaxInt-kept {
		return 0, nil, errLimit
	}
	return kept + added, func() any { return strings.Replace(s, old, replacement, count) }, nil
}
