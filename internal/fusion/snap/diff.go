package snap

import (
	"fmt"
	"math"
	"reflect"
	"time"
	"unsafe"
)

// Diff compares two graphs of values field by field, unexported ones included,
// and says where the first difference lies, or "" if there is none. Pointers
// are alike if they lead to alike objects, and the objects of one graph must
// pair with those of the other one to one; external objects must be the same.
// Functions are alike if both or neither are set. It is for tests: it is slow.
func Diff(a, b any, o Options) string {
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if va.Type() != vb.Type() || va.Kind() != reflect.Pointer {
		return "the roots differ in type or are no pointers"
	}
	d := &differ{ab: map[objKey]unsafe.Pointer{}, ba: map[objKey]unsafe.Pointer{}, ext: map[objKey]bool{}}
	for _, x := range o.External {
		v := reflect.ValueOf(x)
		d.ext[objKey{v.UnsafePointer(), v.Type().Elem()}] = true
	}
	d.pointer(va, vb, "root")
	for len(d.queue) > 0 || len(d.later) > 0 {
		for len(d.queue) > 0 {
			x := d.queue[0]
			d.queue = d.queue[1:]
			d.value(x.a, x.b, x.path)
			if d.found != "" {
				return d.found
			}
		}
		// Maps keyed by pointers, now that more pairs are known.
		later := d.later
		d.later = nil
		for _, m := range later {
			d.keyed(m.a, m.b, m.path)
			if d.found != "" {
				return d.found
			}
		}
	}
	return d.found
}

type item struct {
	a, b reflect.Value
	path string
}

type differ struct {
	ab, ba map[objKey]unsafe.Pointer
	parent *differ // whose pairs hold too
	ext    map[objKey]bool
	queue  []item
	later  []item
	found  string
}

func (d *differ) differ(path, format string, a ...any) {
	if d.found == "" {
		d.found = path + ": " + fmt.Sprintf(format, a...)
	}
}

func readable(v reflect.Value) reflect.Value {
	if v.CanInterface() || !v.CanAddr() {
		return v
	}
	return reflect.NewAt(v.Type(), v.Addr().UnsafePointer()).Elem()
}

func (d *differ) pointer(a, b reflect.Value, path string) {
	if a.IsNil() || b.IsNil() {
		if a.IsNil() != b.IsNil() {
			d.differ(path, "nil on one side only")
		}
		return
	}
	t := a.Type().Elem()
	ka, kb := objKey{a.UnsafePointer(), t}, objKey{b.UnsafePointer(), t}
	if d.ext[ka] || d.ext[kb] {
		if ka != kb {
			d.differ(path, "not the same external object")
		}
		return
	}
	pa, okA := d.pairs(ka, true)
	pb, okB := d.pairs(kb, false)
	switch {
	case okA && pa != kb.p, okB && pb != ka.p:
		d.differ(path, "objects that pair otherwise elsewhere")
	case okA:
	default:
		d.ab[ka], d.ba[kb] = kb.p, ka.p
		d.queue = append(d.queue, item{a.Elem(), b.Elem(), "(*" + path + ")"})
	}
}

// pairs looks a key up in the pairs of a to b, or of b to a, here and in the
// differs that this one tries for.
func (d *differ) pairs(k objKey, fromA bool) (unsafe.Pointer, bool) {
	for x := d; x != nil; x = x.parent {
		m := x.ba
		if fromA {
			m = x.ab
		}
		if p, ok := m[k]; ok {
			return p, true
		}
	}
	return nil, false
}

func (d *differ) value(a, b reflect.Value, path string) {
	if d.found != "" {
		return
	}
	a, b = readable(a), readable(b)
	switch a.Kind() {
	case reflect.Bool:
		if a.Bool() != b.Bool() {
			d.differ(path, "%v and %v", a.Bool(), b.Bool())
		}
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		if a.Int() != b.Int() {
			d.differ(path, "%d and %d", a.Int(), b.Int())
		}
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		if a.Uint() != b.Uint() {
			d.differ(path, "%d and %d", a.Uint(), b.Uint())
		}
	case reflect.Float32, reflect.Float64:
		if math.Float64bits(a.Float()) != math.Float64bits(b.Float()) {
			d.differ(path, "%v and %v", a.Float(), b.Float())
		}
	case reflect.Complex64, reflect.Complex128:
		if a.Complex() != b.Complex() {
			d.differ(path, "%v and %v", a.Complex(), b.Complex())
		}
	case reflect.String:
		if a.String() != b.String() {
			d.differ(path, "%q and %q", a.String(), b.String())
		}
	case reflect.Pointer:
		d.pointer(a, b, path)
	case reflect.Interface:
		if a.IsNil() || b.IsNil() {
			if a.IsNil() != b.IsNil() {
				d.differ(path, "nil on one side only")
			}
			return
		}
		if a.Elem().Type() != b.Elem().Type() {
			d.differ(path, "a %v and a %v", a.Elem().Type(), b.Elem().Type())
			return
		}
		ea, eb := a.Elem(), b.Elem()
		if ea.Kind() != reflect.Pointer {
			ca, cb := reflect.New(ea.Type()).Elem(), reflect.New(eb.Type()).Elem()
			ca.Set(ea)
			cb.Set(eb)
			ea, eb = ca, cb
		}
		d.value(ea, eb, path)
	case reflect.Func, reflect.Chan:
		if a.IsNil() != b.IsNil() {
			d.differ(path, "set on one side only")
		}
	case reflect.Array:
		for i := range a.Len() {
			d.value(a.Index(i), b.Index(i), fmt.Sprintf("%s[%d]", path, i))
		}
	case reflect.Slice:
		if a.IsNil() != b.IsNil() {
			d.differ(path, "nil on one side only")
			return
		}
		if a.Len() != b.Len() {
			d.differ(path, "%d and %d long", a.Len(), b.Len())
			return
		}
		for i := range a.Len() {
			d.value(a.Index(i), b.Index(i), fmt.Sprintf("%s[%d]", path, i))
		}
	case reflect.Struct:
		t := a.Type()
		if t == timeType {
			ta, tb := a.Interface().(time.Time), b.Interface().(time.Time)
			if !ta.Equal(tb) {
				d.differ(path, "%v and %v", ta, tb)
			}
			return
		}
		for i := range t.NumField() {
			d.value(a.Field(i), b.Field(i), path+"."+t.Field(i).Name)
		}
	case reflect.Map:
		if a.IsNil() != b.IsNil() {
			d.differ(path, "nil on one side only")
			return
		}
		if a.Len() != b.Len() {
			d.differ(path, "%d and %d entries", a.Len(), b.Len())
			return
		}
		if a.Type().Key().Kind() == reflect.Pointer {
			d.later = append(d.later, item{a, b, path})
			return
		}
		if !pod(a.Type().Key()) && a.Type().Key().Kind() != reflect.String {
			d.differ(path, "maps keyed by %v cannot be compared", a.Type().Key())
			return
		}
		it := a.MapRange()
		for it.Next() {
			vb := b.MapIndex(it.Key())
			if !vb.IsValid() {
				d.differ(path, "key %v on one side only", it.Key())
				return
			}
			d.value(copyOf(it.Value()), copyOf(vb), fmt.Sprintf("%s[%v]", path, it.Key()))
		}
	}
}

// copyOf is an addressable copy, so that unexported fields can be read.
func copyOf(v reflect.Value) reflect.Value {
	c := reflect.New(v.Type()).Elem()
	c.Set(v)
	return c
}

// keyed compares maps keyed by pointers through the pairs found so far. A key
// that is met nowhere else is paired with one of the other map that is alike.
func (d *differ) keyed(a, b reflect.Value, path string) {
	t := a.Type().Key().Elem()
	var alone []reflect.Value
	it := a.MapRange()
	for it.Next() {
		k := it.Key()
		var kb reflect.Value
		switch {
		case k.IsNil():
			kb = k
		case d.ext[objKey{k.UnsafePointer(), t}]:
			kb = k
		default:
			p, ok := d.pairs(objKey{k.UnsafePointer(), t}, true)
			if !ok {
				alone = append(alone, k)
				continue
			}
			kb = reflect.NewAt(t, p)
		}
		vb := b.MapIndex(kb)
		if !vb.IsValid() {
			d.differ(path, "key %v on one side only", k)
			return
		}
		d.value(copyOf(it.Value()), copyOf(vb), fmt.Sprintf("%s[%v]", path, k))
	}
	if len(alone) == 0 {
		return
	}
	var free []reflect.Value
	for _, k := range b.MapKeys() {
		if !k.IsNil() && !d.ext[objKey{k.UnsafePointer(), t}] {
			if _, ok := d.pairs(objKey{k.UnsafePointer(), t}, false); !ok {
				free = append(free, k)
			}
		}
	}
	for _, k := range alone {
		found := -1
		for i, kb := range free {
			if d.try(k, kb) {
				found = i
				break
			}
		}
		if found < 0 {
			d.differ(path, "key %v, met nowhere else, has no alike key on the other side", k)
			return
		}
		kb := free[found]
		free = append(free[:found], free[found+1:]...)
		d.value(copyOf(a.MapIndex(k)), copyOf(b.MapIndex(kb)), fmt.Sprintf("%s[%v]", path, k))
	}
}

// try says whether two objects are alike, and keeps the pairs it made if so.
func (d *differ) try(a, b reflect.Value) bool {
	x := &differ{ab: map[objKey]unsafe.Pointer{}, ba: map[objKey]unsafe.Pointer{}, ext: d.ext, parent: d}
	x.pointer(a, b, "")
	for len(x.queue) > 0 && x.found == "" {
		it := x.queue[0]
		x.queue = x.queue[1:]
		x.value(it.a, it.b, it.path)
	}
	if x.found != "" {
		return false
	}
	for k, v := range x.ab {
		d.ab[k] = v
	}
	for k, v := range x.ba {
		d.ba[k] = v
	}
	d.later = append(d.later, x.later...)
	return true
}
