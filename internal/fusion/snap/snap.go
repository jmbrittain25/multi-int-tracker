// Package snap writes a whole graph of Go values to a stream and reads it back
// into new memory, so that a program can stop and go on later from where it was.
//
// Every object that a pointer leads to is written once and read back as one
// object, so cycles, shared objects and maps keyed by pointers survive.
// Unexported fields are included: nothing has to be listed by hand, and a field
// that is added later is saved without a change here. What cannot be saved is
// said, not skipped quietly:
//
//   - A function or channel is not written. Read leaves it nil and lists where
//     one was set (Stats.Funcs), so that the caller can set it again or refuse.
//   - The dynamic type of an interface must be registered (Registry).
//   - Objects that the program has anyway, such as tables that it is built
//     with, are given as External: they are not written, and the reader gives
//     its own in the same order.
//   - Two slices that share memory come back apart. Code that counts on that,
//     or holds a pointer into the middle of a slice or struct that is saved on
//     its own, behaves otherwise after Read. A test that runs on after a Read
//     and compares with a run that never stopped finds that.
//
// The stream begins with a hash of all the types that it can hold (Schema), so
// that one build never reads what another build with other types wrote. It is
// made for the same build on the same kind of machine: plain data is copied as
// it lies in memory.
package snap

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"time"
	"unsafe"
)

const (
	magic   = "GOSNAP\x00"
	trailer = "GOSNAP-END"
	format  = 1
)

// ErrSchema says that a stream was written by a program with other types.
var ErrSchema = errors.New("snap: written by a program with other types")

// Registry holds the types that may stand in an interface.
type Registry struct {
	byName map[string]reflect.Type
	names  map[reflect.Type]string
}

// NewRegistry registers the dynamic types of some values, such as &rand.PCG{}.
func NewRegistry(values ...any) *Registry {
	r := &Registry{byName: map[string]reflect.Type{}, names: map[reflect.Type]string{}}
	for _, v := range values {
		r.Register(v)
	}
	return r
}

// Register adds the dynamic type of a value.
func (r *Registry) Register(v any) {
	t := reflect.TypeOf(v)
	n := typeName(t)
	r.byName[n] = t
	r.names[t] = n
}

func typeName(t reflect.Type) string {
	switch {
	case t.Name() != "":
		return t.PkgPath() + "." + t.Name()
	case t.Kind() == reflect.Pointer:
		return "*" + typeName(t.Elem())
	}
	return t.String()
}

// Options say what is not written, and which types interfaces may hold.
type Options struct {
	// External are pointers to objects that are not written. The reader gives
	// pointers to its own, of the same types, in the same order.
	External []any
	Registry *Registry
	// Sizes makes Write count the bytes of each type of object.
	Sizes bool
}

// Stats tell what was written or read.
type Stats struct {
	Objects int      // behind pointers
	Funcs   []string // where a function or channel was set, as Type.Field
	Bytes   int64    // before compression
	// By type of object, how many and how many bytes, with Options.Sizes.
	Sizes map[string][2]int64
}

type counter struct {
	w io.Writer
	n int64
}

func (c *counter) Write(b []byte) (int, error) {
	n, err := c.w.Write(b)
	c.n += int64(n)
	return n, err
}

type objKey struct {
	p unsafe.Pointer
	t reflect.Type
}

// failure is how errors leave the depths; Write and Read recover them.
type failure struct{ err error }

func fail(format string, a ...any) { panic(failure{fmt.Errorf("snap: "+format, a...)}) }

func catch(err *error) {
	if r := recover(); r != nil {
		f, ok := r.(failure)
		if !ok {
			panic(r)
		}
		*err = f.err
	}
}

// Write writes the graph of values that root, a pointer, leads to.
func Write(w io.Writer, root any, o Options) (st Stats, err error) {
	defer catch(&err)
	rv := reflect.ValueOf(root)
	if rv.Kind() != reflect.Pointer || rv.IsNil() {
		return st, errors.New("snap: the root must be a pointer")
	}
	pl := newPlanner(o.Registry)
	cw := &counter{w: w}
	e := &encoder{w: bufio.NewWriterSize(cw, 1<<20), pl: pl, ids: map[objKey]uint64{}}
	pos := func() int64 { return cw.n + int64(e.w.Buffered()) }
	var sizes map[reflect.Type][2]int64
	if o.Sizes {
		sizes = map[reflect.Type][2]int64{}
	}
	e.raw([]byte(magic))
	e.uint(format)
	sum := pl.schema(rv.Type().Elem())
	e.raw(sum[:])
	e.uint(uint64(len(o.External)))
	e.next = 1
	for _, x := range o.External {
		v := reflect.ValueOf(x)
		if v.Kind() != reflect.Pointer || v.IsNil() {
			return st, errors.New("snap: external objects must be pointers")
		}
		e.ids[objKey{v.UnsafePointer(), v.Type().Elem()}] = e.next
		e.next++
	}
	e.ref(rv.UnsafePointer(), rv.Type().Elem())
	for i := 0; i < len(e.queue); i++ {
		k := e.queue[i]
		if sizes == nil {
			pl.get(k.t).enc(e, k.p)
			continue
		}
		at := pos()
		pl.get(k.t).enc(e, k.p)
		x := sizes[k.t]
		sizes[k.t] = [2]int64{x[0] + 1, x[1] + pos() - at}
	}
	e.raw([]byte(trailer))
	e.uint(uint64(len(e.queue)))
	if err := e.w.Flush(); err != nil {
		return st, err
	}
	st = Stats{Objects: len(e.queue), Funcs: e.funcs, Bytes: cw.n}
	if sizes != nil {
		st.Sizes = map[string][2]int64{}
		for t, x := range sizes {
			st.Sizes[typeName(t)] = x
		}
	}
	return st, nil
}

// Read reads what Write wrote into root, a pointer to a value of the same
// type, which it overwrites.
func Read(r io.Reader, root any, o Options) (st Stats, err error) {
	defer catch(&err)
	rv := reflect.ValueOf(root)
	if rv.Kind() != reflect.Pointer || rv.IsNil() {
		return st, errors.New("snap: the root must be a pointer")
	}
	pl := newPlanner(o.Registry)
	d := &decoder{r: bufio.NewReaderSize(r, 1<<20), pl: pl}
	head := make([]byte, len(magic))
	d.raw(head)
	if string(head) != magic {
		return st, errors.New("snap: not a snapshot")
	}
	if v := d.uint(); v != format {
		return st, fmt.Errorf("%w: format %d", ErrSchema, v)
	}
	var sum [32]byte
	d.raw(sum[:])
	if sum != pl.schema(rv.Type().Elem()) {
		return st, ErrSchema
	}
	if n := d.uint(); n != uint64(len(o.External)) {
		return st, fmt.Errorf("snap: written with %d external objects, %d given", n, len(o.External))
	}
	d.objs = []unsafe.Pointer{nil}
	d.types = []reflect.Type{nil}
	for _, x := range o.External {
		v := reflect.ValueOf(x)
		if v.Kind() != reflect.Pointer || v.IsNil() {
			return st, errors.New("snap: external objects must be pointers")
		}
		d.objs = append(d.objs, v.UnsafePointer())
		d.types = append(d.types, v.Type().Elem())
	}
	d.objs = append(d.objs, rv.UnsafePointer())
	d.types = append(d.types, rv.Type().Elem())
	d.queue = append(d.queue, uint64(len(d.objs)-1))
	for i := 0; i < len(d.queue); i++ {
		id := d.queue[i]
		pl.get(d.types[id]).dec(d, d.objs[id])
	}
	tail := make([]byte, len(trailer))
	d.raw(tail)
	if string(tail) != trailer || d.uint() != uint64(len(d.queue)) {
		return st, errors.New("snap: the end of the stream is wrong")
	}
	return Stats{Objects: len(d.queue), Funcs: d.funcs}, nil
}

// Schema is the hash of all types that a root can lead to, as a stream begins
// with it.
func Schema(root any, o Options) [32]byte {
	return newPlanner(o.Registry).schema(reflect.TypeOf(root).Elem())
}

type encoder struct {
	w     *bufio.Writer
	pl    *planner
	ids   map[objKey]uint64
	next  uint64
	queue []objKey
	funcs []string
	buf   [binary.MaxVarintLen64]byte
}

func (e *encoder) raw(b []byte) { e.w.Write(b) }

func (e *encoder) uint(v uint64) {
	n := binary.PutUvarint(e.buf[:], v)
	e.w.Write(e.buf[:n])
}

func (e *encoder) str(s string) {
	e.uint(uint64(len(s)))
	e.w.WriteString(s)
}

func (e *encoder) ref(p unsafe.Pointer, t reflect.Type) uint64 {
	k := objKey{p, t}
	if id, ok := e.ids[k]; ok {
		return id
	}
	id := e.next
	e.next++
	e.ids[k] = id
	e.queue = append(e.queue, k)
	return id
}

type decoder struct {
	r     *bufio.Reader
	pl    *planner
	objs  []unsafe.Pointer
	types []reflect.Type
	queue []uint64
	funcs []string
}

func (d *decoder) raw(b []byte) {
	if _, err := io.ReadFull(d.r, b); err != nil {
		fail("reading: %v", err)
	}
}

func (d *decoder) uint() uint64 {
	v, err := binary.ReadUvarint(d.r)
	if err != nil {
		fail("reading: %v", err)
	}
	return v
}

func (d *decoder) str() string {
	n := d.uint()
	if n > 1<<31 {
		fail("a string of %d bytes", n)
	}
	b := make([]byte, n)
	d.raw(b)
	return unsafe.String(unsafe.SliceData(b), len(b))
}

// obj is the object of an id, made when the id first comes up.
func (d *decoder) obj(id uint64, t reflect.Type) unsafe.Pointer {
	switch {
	case id < uint64(len(d.objs)):
		if d.types[id] != t {
			fail("object %d is a %v, not a %v", id, d.types[id], t)
		}
		return d.objs[id]
	case id != uint64(len(d.objs)):
		fail("object %d comes before %d", id, len(d.objs))
	}
	p := reflect.New(t).UnsafePointer()
	d.objs = append(d.objs, p)
	d.types = append(d.types, t)
	d.queue = append(d.queue, id)
	return p
}

// plan is how to write and read one type.
type plan struct {
	t   reflect.Type
	pod bool // plain memory: copied as it is
	enc func(e *encoder, p unsafe.Pointer)
	dec func(d *decoder, p unsafe.Pointer)
}

type planner struct {
	plans map[reflect.Type]*plan
	reg   *Registry
}

func newPlanner(r *Registry) *planner {
	if r == nil {
		r = NewRegistry()
	}
	return &planner{plans: map[reflect.Type]*plan{}, reg: r}
}

var timeType = reflect.TypeFor[time.Time]()

// pod says whether a type is plain memory, with nothing that points elsewhere.
func pod(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return true
	case reflect.Array:
		return pod(t.Elem())
	case reflect.Struct:
		for i := range t.NumField() {
			if !pod(t.Field(i).Type) {
				return false
			}
		}
		return true
	}
	return false
}

func bytesAt(p unsafe.Pointer, n uintptr) []byte { return unsafe.Slice((*byte)(p), n) }

func (pl *planner) get(t reflect.Type) *plan {
	if p := pl.plans[t]; p != nil {
		return p
	}
	p := &plan{t: t, pod: pod(t)}
	pl.plans[t] = p
	pl.build(p, t.String())
	return p
}

// build makes the functions of a plan. where names the place of the type, for
// errors about functions and interfaces.
func (pl *planner) build(p *plan, where string) {
	t := p.t
	size := t.Size()
	if p.pod {
		p.enc = func(e *encoder, ptr unsafe.Pointer) { e.raw(bytesAt(ptr, size)) }
		p.dec = func(d *decoder, ptr unsafe.Pointer) { d.raw(bytesAt(ptr, size)) }
		return
	}
	if t == timeType {
		p.enc = func(e *encoder, ptr unsafe.Pointer) {
			b, err := (*time.Time)(ptr).MarshalBinary()
			if err != nil {
				fail("%s: %v", where, err)
			}
			e.uint(uint64(len(b)))
			e.raw(b)
		}
		p.dec = func(d *decoder, ptr unsafe.Pointer) {
			b := make([]byte, d.uint())
			d.raw(b)
			if err := (*time.Time)(ptr).UnmarshalBinary(b); err != nil {
				fail("%s: %v", where, err)
			}
		}
		return
	}
	switch t.Kind() {
	case reflect.String:
		p.enc = func(e *encoder, ptr unsafe.Pointer) { e.str(*(*string)(ptr)) }
		p.dec = func(d *decoder, ptr unsafe.Pointer) { *(*string)(ptr) = d.str() }
	case reflect.Pointer:
		et := t.Elem()
		pl.get(et) // so that the schema and errors come early
		p.enc = func(e *encoder, ptr unsafe.Pointer) {
			q := *(*unsafe.Pointer)(ptr)
			if q == nil {
				e.uint(0)
				return
			}
			e.uint(e.ref(q, et))
		}
		p.dec = func(d *decoder, ptr unsafe.Pointer) {
			id := d.uint()
			if id == 0 {
				*(*unsafe.Pointer)(ptr) = nil
				return
			}
			*(*unsafe.Pointer)(ptr) = d.obj(id, et)
		}
	case reflect.Slice:
		pl.slice(p)
	case reflect.Array:
		ep := pl.get(t.Elem())
		n, es := uintptr(t.Len()), t.Elem().Size()
		p.enc = func(e *encoder, ptr unsafe.Pointer) {
			for i := range n {
				ep.enc(e, unsafe.Add(ptr, i*es))
			}
		}
		p.dec = func(d *decoder, ptr unsafe.Pointer) {
			for i := range n {
				ep.dec(d, unsafe.Add(ptr, i*es))
			}
		}
	case reflect.Struct:
		pl.structure(p)
	case reflect.Map:
		pl.mapping(p)
	case reflect.Interface:
		pl.iface(p, where)
	case reflect.Func, reflect.Chan:
		p.enc = func(e *encoder, ptr unsafe.Pointer) {
			if *(*unsafe.Pointer)(ptr) == nil {
				e.uint(0)
				return
			}
			e.funcs = append(e.funcs, where)
			e.uint(1)
		}
		p.dec = func(d *decoder, ptr unsafe.Pointer) {
			if d.uint() != 0 {
				d.funcs = append(d.funcs, where)
			}
			*(*unsafe.Pointer)(ptr) = nil
		}
	default:
		panic(failure{fmt.Errorf("snap: %s is a %v, which cannot be saved", where, t.Kind())})
	}
}

type sliceHeader struct {
	data     unsafe.Pointer
	len, cap int
}

func (pl *planner) slice(p *plan) {
	t := p.t
	ep := pl.get(t.Elem())
	es := t.Elem().Size()
	p.enc = func(e *encoder, ptr unsafe.Pointer) {
		h := (*sliceHeader)(ptr)
		if h.data == nil {
			e.uint(0)
			return
		}
		e.uint(uint64(h.len) + 1)
		if ep.pod {
			e.raw(bytesAt(h.data, uintptr(h.len)*es))
			return
		}
		for i := range uintptr(h.len) {
			ep.enc(e, unsafe.Add(h.data, i*es))
		}
	}
	p.dec = func(d *decoder, ptr unsafe.Pointer) {
		n := d.uint()
		v := reflect.NewAt(t, ptr).Elem()
		if n == 0 {
			v.SetZero()
			return
		}
		n--
		if n > 1<<31 {
			fail("a slice of %d", n)
		}
		s := reflect.MakeSlice(t, int(n), int(n))
		v.Set(s)
		data := (*sliceHeader)(ptr).data
		if ep.pod {
			d.raw(bytesAt(data, uintptr(n)*es))
			return
		}
		for i := range uintptr(n) {
			ep.dec(d, unsafe.Add(data, i*es))
		}
	}
}

// structure writes runs of plain fields as one piece of memory.
func (pl *planner) structure(p *plan) {
	t := p.t
	type part struct {
		off, size uintptr
		plan      *plan // nil: plain memory
	}
	var parts []part
	for i := range t.NumField() {
		f := t.Field(i)
		if f.Type.Size() == 0 {
			continue
		}
		if pod(f.Type) {
			if k := len(parts); k > 0 && parts[k-1].plan == nil && parts[k-1].off+parts[k-1].size <= f.Offset {
				parts[k-1].size = f.Offset + f.Type.Size() - parts[k-1].off
				continue
			}
			parts = append(parts, part{f.Offset, f.Type.Size(), nil})
			continue
		}
		fp := pl.get(f.Type)
		if k := f.Type.Kind(); k == reflect.Func || k == reflect.Chan || k == reflect.Interface {
			// Its own plan, to say where it is.
			fp = &plan{t: f.Type}
			pl.build(fp, typeName(t)+"."+f.Name)
		}
		parts = append(parts, part{f.Offset, f.Type.Size(), fp})
	}
	p.enc = func(e *encoder, ptr unsafe.Pointer) {
		for _, x := range parts {
			if x.plan == nil {
				e.raw(bytesAt(unsafe.Add(ptr, x.off), x.size))
			} else {
				x.plan.enc(e, unsafe.Add(ptr, x.off))
			}
		}
	}
	p.dec = func(d *decoder, ptr unsafe.Pointer) {
		for _, x := range parts {
			if x.plan == nil {
				d.raw(bytesAt(unsafe.Add(ptr, x.off), x.size))
			} else {
				x.plan.dec(d, unsafe.Add(ptr, x.off))
			}
		}
	}
}

func (pl *planner) mapping(p *plan) {
	t := p.t
	kt, vt := t.Key(), t.Elem()
	kp, vp := pl.get(kt), pl.get(vt)
	sortable := false
	switch kt.Kind() {
	case reflect.String, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		sortable = true
	}
	p.enc = func(e *encoder, ptr unsafe.Pointer) {
		m := reflect.NewAt(t, ptr).Elem()
		if m.IsNil() {
			e.uint(0)
			return
		}
		e.uint(uint64(m.Len()) + 1)
		k, v := reflect.New(kt).Elem(), reflect.New(vt).Elem()
		kptr, vptr := k.Addr().UnsafePointer(), v.Addr().UnsafePointer()
		if sortable {
			// In order, so that the same state gives the same bytes.
			keys := m.MapKeys()
			slices.SortFunc(keys, compareKeys)
			for _, key := range keys {
				k.Set(key)
				v.Set(m.MapIndex(key))
				kp.enc(e, kptr)
				vp.enc(e, vptr)
			}
			return
		}
		it := m.MapRange()
		for it.Next() {
			k.SetIterKey(it)
			v.SetIterValue(it)
			kp.enc(e, kptr)
			vp.enc(e, vptr)
		}
	}
	p.dec = func(d *decoder, ptr unsafe.Pointer) {
		n := d.uint()
		m := reflect.NewAt(t, ptr).Elem()
		if n == 0 {
			m.SetZero()
			return
		}
		n--
		if n > 1<<31 {
			fail("a map of %d", n)
		}
		m.Set(reflect.MakeMapWithSize(t, int(n)))
		k, v := reflect.New(kt).Elem(), reflect.New(vt).Elem()
		kptr, vptr := k.Addr().UnsafePointer(), v.Addr().UnsafePointer()
		for range n {
			kp.dec(d, kptr)
			vp.dec(d, vptr)
			m.SetMapIndex(k, v)
		}
	}
}

func compareKeys(a, b reflect.Value) int {
	switch a.Kind() {
	case reflect.String:
		return strings.Compare(a.String(), b.String())
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		x, y := a.Uint(), b.Uint()
		switch {
		case x < y:
			return -1
		case x > y:
			return 1
		}
		return 0
	}
	x, y := a.Int(), b.Int()
	switch {
	case x < y:
		return -1
	case x > y:
		return 1
	}
	return 0
}

func (pl *planner) iface(p *plan, where string) {
	t := p.t
	for _, dt := range pl.reg.byName {
		if dt.Implements(t) {
			pl.get(dt)
		}
	}
	p.enc = func(e *encoder, ptr unsafe.Pointer) {
		v := reflect.NewAt(t, ptr).Elem()
		if v.IsNil() {
			e.uint(0)
			return
		}
		dyn := v.Elem()
		dt := dyn.Type()
		name, ok := pl.reg.names[dt]
		if !ok {
			fail("%s holds a %v, which is not registered", where, dt)
		}
		e.str(name)
		if dt.Kind() == reflect.Pointer {
			if dyn.IsNil() {
				e.uint(0)
				return
			}
			e.uint(e.ref(dyn.UnsafePointer(), dt.Elem()))
			return
		}
		c := reflect.New(dt)
		c.Elem().Set(dyn)
		pl.get(dt).enc(e, c.UnsafePointer())
	}
	p.dec = func(d *decoder, ptr unsafe.Pointer) {
		v := reflect.NewAt(t, ptr).Elem()
		n := d.uint()
		if n == 0 {
			v.SetZero()
			return
		}
		b := make([]byte, n)
		d.raw(b)
		dt, ok := pl.reg.byName[string(b)]
		if !ok {
			fail("%s holds a %s, which is not registered", where, b)
		}
		if dt.Kind() == reflect.Pointer {
			id := d.uint()
			if id == 0 {
				v.Set(reflect.Zero(dt))
				return
			}
			v.Set(reflect.NewAt(dt.Elem(), d.obj(id, dt.Elem())))
			return
		}
		c := reflect.New(dt)
		pl.get(dt).dec(d, c.UnsafePointer())
		v.Set(c.Elem())
	}
}

// schema hashes the layout of every type that a root can lead to, and of the
// registered ones.
func (pl *planner) schema(root reflect.Type) [32]byte {
	var b strings.Builder
	fmt.Fprintf(&b, "%s/%s\n", runtime.GOARCH, runtime.Version())
	seen := map[reflect.Type]bool{}
	var walk func(t reflect.Type)
	walk = func(t reflect.Type) {
		if seen[t] {
			fmt.Fprintf(&b, "@%s;", typeName(t))
			return
		}
		seen[t] = true
		fmt.Fprintf(&b, "%s:%v:%d{", typeName(t), t.Kind(), t.Size())
		switch t.Kind() {
		case reflect.Pointer, reflect.Slice:
			walk(t.Elem())
		case reflect.Array:
			fmt.Fprintf(&b, "%d;", t.Len())
			walk(t.Elem())
		case reflect.Map:
			walk(t.Key())
			walk(t.Elem())
		case reflect.Struct:
			if t == timeType {
				break
			}
			for i := range t.NumField() {
				f := t.Field(i)
				fmt.Fprintf(&b, "%s@%d ", f.Name, f.Offset)
				walk(f.Type)
			}
		}
		b.WriteString("}")
	}
	walk(root)
	for _, n := range slices.Sorted(func(yield func(string) bool) {
		for n := range pl.reg.byName {
			if !yield(n) {
				return
			}
		}
	}) {
		b.WriteString("\n" + n + "=")
		walk(pl.reg.byName[n])
	}
	return sha256.Sum256([]byte(b.String()))
}
