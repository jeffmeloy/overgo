package artifact

import (
	"fmt"
	"reflect"
	"slices"
)

func IDPointer(id ID) *ID { return new(id) }

// ClonePointer returns an independent copy of a pointed-to value; nil stays
// nil. This is the single owner of the optional-field copy idiom.
func ClonePointer[T any](value *T) *T {
	if value == nil {
		return nil
	}
	return new(*value)
}

func CloneID(id *ID) *ID { return ClonePointer(id) }

func CloneAliasBindings(bindings []AliasBinding) []AliasBinding {
	result := slices.Clone(bindings)
	for index := range result {
		result[index].Previous = CloneID(result[index].Previous)
	}
	return result
}

// DeepCopy returns the copy a document codec makes of a T before it canonicalizes or hands the value out.
//   - the copy shares no slice, map or pointer target with its original
//   - a nil slice, map or pointer stays nil and an empty one stays empty, because a document's JSON identity tells null from []
//   - an interface, func or channel value and a map key are copied as they are
//   - DeepCopy panics when T holds an unexported field other than an embedded struct with a slice, map or pointer, because reflection cannot replace it
//   - so a codec of such a type is refused when its package initializes and never while it copies a document.
//   - T's copy is planned once: a copy visits only the fields that can hold a slice, map or pointer, and the assignment copies every other one.
func DeepCopy[T any]() func(T) T {
	plan, err := copyPlanner{}.plan(reflect.TypeFor[T]())
	if err != nil {
		panic(fmt.Sprintf("artifact: no deep copy of %s: %v", reflect.TypeFor[T](), err))
	}
	if plan == nil {
		return func(value T) T { return value }
	}
	return func(value T) T {
		(*plan)(reflect.ValueOf(&value).Elem())
		return value
	}
}

// copyPlan replaces, in place, each slice, map and pointer target that a value shares with its original by a copy.
//   - a nil *copyPlan is the plan of a type that holds no slice, map or pointer, which assignment copies whole
type copyPlan func(reflect.Value)

// copyPlanner holds the plan of each type planned so far.
//   - a type the planner meets again while planning it reaches itself through a slice, map or pointer, so its entry is already non-nil
type copyPlanner map[reflect.Type]*copyPlan

// plan returns t's copy plan.
//   - err != nil <=> a field within t holds a slice, map or pointer that reflection cannot replace: an unexported field other than an embedded struct
func (plans copyPlanner) plan(t reflect.Type) (*copyPlan, error) {
	if plan, seen := plans[t]; seen {
		return plan, nil
	}
	plan := new(copyPlan)
	plans[t] = plan
	switch t.Kind() {
	case reflect.Pointer:
		element, err := plans.plan(t.Elem())
		*plan = func(value reflect.Value) {
			if value.IsNil() {
				return
			}
			target := reflect.New(t.Elem())
			target.Elem().Set(value.Elem())
			value.Set(target)
			if element != nil {
				(*element)(target.Elem())
			}
		}
		return plan, err
	case reflect.Map:
		element, err := plans.plan(t.Elem())
		*plan = func(value reflect.Value) {
			if value.IsNil() {
				return
			}
			copied := reflect.MakeMapWithSize(t, value.Len())
			key, entry := reflect.New(t.Key()).Elem(), reflect.New(t.Elem()).Elem()
			for item := value.MapRange(); item.Next(); {
				key.SetIterKey(item)
				entry.SetIterValue(item)
				if element != nil {
					(*element)(entry)
				}
				copied.SetMapIndex(key, entry)
			}
			value.Set(copied)
		}
		return plan, err
	case reflect.Slice:
		element, err := plans.plan(t.Elem())
		*plan = func(value reflect.Value) {
			if value.IsNil() {
				return
			}
			copied := reflect.MakeSlice(t, value.Len(), value.Len())
			reflect.Copy(copied, value)
			value.Set(copied)
			if element != nil {
				for index := range copied.Len() {
					(*element)(copied.Index(index))
				}
			}
		}
		return plan, err
	case reflect.Array:
		element, err := plans.plan(t.Elem())
		if element == nil {
			plans[t] = nil
			return nil, err
		}
		*plan = func(value reflect.Value) {
			for index := range value.Len() {
				(*element)(value.Index(index))
			}
		}
		return plan, err
	case reflect.Struct:
		type fieldPlan struct {
			index int
			plan  *copyPlan
		}
		var fields []fieldPlan
		for index := range t.NumField() {
			field := t.Field(index)
			fieldCopy, err := plans.plan(field.Type)
			if fieldCopy != nil && !copied(field) {
				return nil, fmt.Errorf("unexported field %s.%s of type %s holds a reference the copy would share", t, field.Name, field.Type)
			}
			if err != nil {
				return nil, err
			}
			if fieldCopy != nil {
				fields = append(fields, fieldPlan{index, fieldCopy})
			}
		}
		if len(fields) == 0 {
			plans[t] = nil
			return nil, nil
		}
		*plan = func(value reflect.Value) {
			for _, field := range fields {
				(*field.plan)(value.Field(field.index))
			}
		}
		return plan, nil
	}
	plans[t] = nil
	return nil, nil
}

// copied reports whether a copy plan reaches a struct field.
//   - reflection sets an exported field and the exported fields of an embedded struct, and no other unexported field
func copied(field reflect.StructField) bool {
	return field.IsExported() || field.Anonymous && field.Type.Kind() == reflect.Struct
}
