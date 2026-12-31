package fusion

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/class"
	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// Settings say how the fusion joins what it sees into entities: how long an
// entity may go unseen and still be joined by place and motion (the horizon),
// how sure a join must be (the match threshold), and a few more. They are set
// globally, and may be set again for a domain, a type (a group of classes) or a
// class. An entity takes the settings of the most specific level that it is
// known to belong to with enough probability (the confidence of that level),
// and that has settings of its own. Whatever that level leaves open comes from
// the level above it: class, then its type, then the domain of the class, then
// global.
//
// What a person sets holds, at its level and at all levels below it that do not
// set it again. Only what is left open there is learned from the fusion's own
// evidence (see tuning.go); and else it is the default.
type Settings struct {
	Global  Params            `json:"global"`
	Domains map[string]Params `json:"domains,omitempty"` // ground, maritime, air
	Types   map[string]Params `json:"types,omitempty"`   // by name of a type in TypeClasses
	Classes map[string]Params `json:"classes,omitempty"` // by class ID, as in internal/class
	// TypeClasses groups classes into types. Empty means DefaultTypes. A class
	// is in one type at most, and the classes of a type are of one domain.
	TypeClasses map[string][]string `json:"type_classes,omitempty"`
	Window      Window              `json:"window"`
	Learn       Learning            `json:"learn"`

	table   *table
	learned map[string]Learnt // by level
}

// Params are the settings of one level. A field that is not given comes from
// the level above.
type Params struct {
	// Horizon is how long an entity may go unseen and still be joined by place
	// and motion. An entity unseen for longer is written once more as dormant
	// and leaves the working set (see Window).
	Horizon *Duration `json:"horizon,omitempty"`
	// Threshold is the least probability for a join, by the learned model: at
	// 0.5 a join is made when it is likelier than not. Higher joins less and
	// mixes up less; lower joins more and breaks less.
	Threshold *float64 `json:"match_threshold,omitempty"`
	// Confidence is how sure the fusion must be that an entity is of this level
	// (its domain, type or class) to use the settings of the level.
	Confidence *float64 `json:"confidence,omitempty"`
	// ByAddress keeps a compact summary of an entity that reports itself, after
	// it went dormant, so that it comes back under its own ID when its address
	// is heard again, however long after. Without it, it comes back as new.
	ByAddress *bool `json:"by_address,omitempty"`
}

// Window keeps the working set of the fusion bounded: what is older than every
// entity's horizon and the lateness of data leaves it.
type Window struct {
	Off bool `json:"off,omitempty"` // keep everything, for ever: the working set only grows
	// Late is how late a file may come and still find its entity: an entity
	// leaves the working set once unseen for its horizon and this long.
	Late Duration `json:"late"`
	// Every is how often, in data time, the window moves.
	Every Duration `json:"every"`
}

// Learning says how settings are learned from the fusion's own evidence.
type Learning struct {
	Off bool `json:"off,omitempty"` // use only what is set, and the defaults
	// HorizonQuantile: the horizon is this quantile of the gaps after which
	// entities were seen again.
	HorizonQuantile float64 `json:"horizon_quantile"`
	// Precision is the least share of right joins at the threshold. 0.5 if
	// an entity mixed up with another costs as much as one broken in two;
	// higher if a mix-up costs more.
	Precision float64 `json:"precision"`
	// Prior is how many samples the level above is worth: a level with few
	// samples of its own stays near its parent.
	Prior float64 `json:"prior_samples"`
	// Least is how many samples a level needs to have learned settings of its own.
	Least float64 `json:"least_samples"`
	// HalfLife is the age of evidence at which it weighs half.
	HalfLife Duration `json:"half_life"`
	// Settle is how long after the end of a piece it is taken as evidence, so
	// that late data has had time to put it in its place.
	Settle Duration `json:"settle"`
	// Every is how often, in data time, learned settings are brought up to date.
	Every Duration `json:"every"`
	// Horizons and Thresholds bound what is learned.
	Horizons   [2]Duration `json:"horizon_range"`
	Thresholds [2]float64  `json:"threshold_range"`
}

// Learnt is what was learned for one level.
type Learnt struct {
	Horizon   float64 `json:"horizon_s,omitempty"`
	Threshold float64 `json:"match_threshold,omitempty"`
	Gaps      float64 `json:"gap_samples"`  // weight of the return gaps it rests on
	Joins     float64 `json:"join_samples"` // and of the joins that were judged
}

// Effective are the settings that apply to one entity.
type Effective struct {
	Level      string  `json:"level"` // "global", "domain:maritime", "type:large_ships", "class:tanker"
	Horizon    float64 `json:"horizon_s"`
	Threshold  float64 `json:"match_threshold"`
	Confidence float64 `json:"confidence"`
	ByAddress  bool    `json:"by_address"`
	Learned    bool    `json:"learned,omitempty"` // horizon or threshold were learned, not set
}

// Entity is what an entity record says of its settings.
func (e Effective) Entity() *feed.EntitySettings {
	return &feed.EntitySettings{Level: e.Level, Horizon: e.Horizon, Threshold: e.Threshold, Learned: e.Learned}
}

// Default settings, before anything is set or learned.
const (
	DefaultHorizon    = 12 * 3600
	DefaultThreshold  = 0.5
	DefaultConfidence = 0.8
	DefaultLate       = 6 * 3600
)

// DefaultTypes are the types that classes fall into, unless the settings say
// otherwise.
var DefaultTypes = map[string][]string{
	"cars":              {"car", "pickup"},
	"heavy_vehicles":    {"box_truck", "tractor_trailer", "bus"},
	"military_vehicles": {"tracked_vehicle", "radar_vehicle", "amphibious_vehicle"},
	"large_ships":       {"container_ship", "bulk_carrier", "tanker", "ferry"},
	"small_boats":       {"fishing_boat", "fast_boat"},
	"warships":          {"patrol_boat", "frigate"},
	"airliners":         {"airliner", "widebody", "turboprop"},
	"small_aircraft":    {"business_jet", "light_aircraft", "helicopter", "drone", "seaplane"},
	"military_aircraft": {"fighter", "transport"},
}

// DefaultSettings are what the fusion uses without a file: one horizon and
// threshold for everything until something is learned, the window on.
func DefaultSettings() *Settings {
	s := &Settings{}
	s.fill()
	if err := s.compile(); err != nil {
		panic(err)
	}
	return s
}

func ptr[T any](v T) *T { return &v }

// fill puts in the defaults of the window and of learning. Those of the
// levels stay apart, so that what a person set can be told from them.
func (s *Settings) fill() {
	w := &s.Window
	if w.Late == 0 {
		w.Late = DefaultLate
	}
	if w.Every == 0 {
		w.Every = 3600
	}
	l := &s.Learn
	if l.HorizonQuantile == 0 {
		l.HorizonQuantile = 0.99
	}
	if l.Precision == 0 {
		l.Precision = 0.5
	}
	if l.Prior == 0 {
		l.Prior = 30
	}
	if l.Least == 0 {
		l.Least = 20
	}
	if l.HalfLife == 0 {
		l.HalfLife = 7 * 86400
	}
	if l.Settle == 0 {
		l.Settle = 2 * 3600
	}
	if l.Every == 0 {
		l.Every = 3600
	}
	if l.Horizons == [2]Duration{} {
		l.Horizons = [2]Duration{1800, 7 * 86400}
	}
	if l.Thresholds == [2]float64{} {
		l.Thresholds = [2]float64{0.1, 0.9}
	}
}

// ReadSettings reads settings from a JSON file; "" gives the defaults.
func ReadSettings(path string) (*Settings, error) {
	if path == "" {
		return DefaultSettings(), nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	s, err := ParseSettings(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

// ParseSettings reads settings from JSON. Fields it does not know are errors,
// so that a misspelt setting does not silently do nothing.
func ParseSettings(b []byte) (*Settings, error) {
	s := &Settings{}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(s); err != nil {
		return nil, err
	}
	s.fill()
	return s, s.compile()
}

// SetHorizon sets the global horizon as a person would, as -forget does.
func (s *Settings) SetHorizon(seconds float64) error {
	s.Global.Horizon = ptr(Duration(seconds))
	return s.compile()
}

// SetThreshold sets the global threshold as a person would.
func (s *Settings) SetThreshold(p float64) error {
	s.Global.Threshold = ptr(p)
	return s.compile()
}

// Use takes learned settings by level, as tuning makes them. Nil forgets them.
func (s *Settings) Use(learned map[string]Learnt) error {
	s.learned = learned
	return s.compile()
}

// Clone is a copy that can be changed on its own.
func (s *Settings) Clone() *Settings {
	b, err := json.Marshal(s)
	if err != nil {
		panic(err)
	}
	o, err := ParseSettings(b)
	if err != nil {
		panic(err)
	}
	o.learned = s.learned
	if err := o.compile(); err != nil {
		panic(err)
	}
	return o
}

// JSON is what a person would write: all that is set, nothing learned.
func (s *Settings) JSON() []byte {
	b, _ := json.MarshalIndent(s, "", "  ")
	return b
}

// level is one level of settings, compiled.
type level struct {
	name   string // as "class:tanker"
	set    Params
	parent int // index of the level above; -1 for global
	own    bool
	eff    Effective
	dom    wire.Kind
}

// table holds all levels: global, the three domains, the types, the classes.
type table struct {
	levels  []level
	types   []int    // levels of types, in order of name
	members [][]int  // class indices of each type
	ofClass []int    // level of each class, by index in Classes
	typeOf  []int    // index in types of each class, or -1
	most    float64  // the longest horizon of all levels
	names   []string // of the types
}

func domainLevel(d wire.Kind) int { return int(d) } // 1 to 3; 0 is global

// compile checks the settings and works out what applies at each level.
func (s *Settings) compile() error {
	var errs []error
	bad := func(format string, a ...any) { errs = append(errs, fmt.Errorf(format, a...)) }
	t := &table{}
	t.levels = append(t.levels, level{name: "global", set: s.Global, parent: -1})
	for d := wire.Ground; d <= wire.Air; d++ {
		t.levels = append(t.levels, level{name: "domain:" + d.String(), set: s.Domains[d.String()], parent: 0, dom: d})
	}
	for k := range s.Domains {
		if d := wire.ParseKind(k); d == wire.Unknown {
			bad("no domain is called %q: ground, maritime or air", k)
		}
	}
	types := s.TypeClasses
	if len(types) == 0 {
		types = DefaultTypes
	}
	t.typeOf = make([]int, len(Classes))
	for i := range t.typeOf {
		t.typeOf[i] = -1
	}
	t.names = slices.Sorted(func(yield func(string) bool) {
		for k := range types {
			if !yield(k) {
				return
			}
		}
	})
	for i, name := range t.names {
		var members []int
		dom := wire.Unknown
		for _, c := range types[name] {
			k, ok := classIdx[c]
			if !ok || c == Other {
				bad("type %s: no class is called %q", name, c)
				continue
			}
			if t.typeOf[k] >= 0 {
				bad("class %s is in two types, %s and %s", c, t.names[t.typeOf[k]], name)
				continue
			}
			t.typeOf[k] = i
			members = append(members, k)
			kd := class.Get(c).Kind
			if dom != wire.Unknown && kd != dom {
				bad("type %s has classes of more than one domain", name)
			}
			dom = kd
		}
		t.members = append(t.members, members)
		t.types = append(t.types, len(t.levels))
		t.levels = append(t.levels, level{name: "type:" + name, set: s.Types[name], parent: domainLevel(dom), dom: dom})
	}
	for k := range s.Types {
		if _, ok := types[k]; !ok {
			bad("no type is called %q", k)
		}
	}
	t.ofClass = make([]int, len(Classes))
	for i := range Classes {
		c := &Classes[i]
		parent := 0
		if c.ID != Other {
			parent = domainLevel(c.Kind)
		}
		if k := t.typeOf[i]; k >= 0 {
			parent = t.types[k]
		}
		t.ofClass[i] = len(t.levels)
		t.levels = append(t.levels, level{name: "class:" + c.ID, set: s.Classes[c.ID], parent: parent, dom: c.Kind})
	}
	for k := range s.Classes {
		if _, ok := classIdx[k]; !ok {
			bad("no class is called %q", k)
		}
	}
	for i := range t.levels {
		l := &t.levels[i]
		p := l.set
		if p.Horizon != nil && *p.Horizon <= 0 {
			bad("%s: the horizon must be above zero", l.name)
		}
		if p.Threshold != nil && (*p.Threshold <= 0 || *p.Threshold >= 1) {
			bad("%s: the match threshold is a probability between 0 and 1", l.name)
		}
		if p.Confidence != nil && (*p.Confidence <= 0 || *p.Confidence > 1) {
			bad("%s: the confidence is a probability above 0, at most 1", l.name)
		}
	}
	if s.Window.Late < 0 || s.Window.Every <= 0 {
		bad("window: late must not be negative and every above zero")
	}
	if q := s.Learn.HorizonQuantile; q <= 0 || q >= 1 {
		bad("learn: the horizon quantile is a probability")
	}
	if p := s.Learn.Precision; p <= 0 || p >= 1 {
		bad("learn: the precision is a probability")
	}
	if err := errors.Join(errs...); err != nil {
		return err
	}
	// Levels come after their parents, so one pass resolves them all.
	for i := range t.levels {
		l := &t.levels[i]
		l.eff = resolve(t, i, s.learned, s.Learn.Off)
		learnt := s.learned[l.name]
		l.own = l.set != (Params{}) || !s.Learn.Off && (learnt.Horizon > 0 || learnt.Threshold > 0)
		t.most = max(t.most, l.eff.Horizon)
	}
	s.table = t
	return nil
}

// resolve works out the settings of level i: each from the nearest level of
// the chain up to global that sets it; else from the nearest that learned it;
// else the default. So what a person set anywhere above keeps learning out.
func resolve(t *table, i int, learned map[string]Learnt, off bool) Effective {
	e := Effective{Level: t.levels[i].name}
	var hasH, hasT, hasC, hasA bool
	for j := i; j >= 0; j = t.levels[j].parent {
		p := t.levels[j].set
		if p.Horizon != nil && !hasH {
			e.Horizon, hasH = float64(*p.Horizon), true
		}
		if p.Threshold != nil && !hasT {
			e.Threshold, hasT = *p.Threshold, true
		}
		if p.Confidence != nil && !hasC {
			e.Confidence, hasC = *p.Confidence, true
		}
		if p.ByAddress != nil && !hasA {
			e.ByAddress, hasA = *p.ByAddress, true
		}
	}
	for j := i; !off && j >= 0 && (!hasH || !hasT); j = t.levels[j].parent {
		l := learned[t.levels[j].name]
		if !hasH && l.Horizon > 0 {
			e.Horizon, e.Learned, hasH = l.Horizon, true, true
		}
		if !hasT && l.Threshold > 0 {
			e.Threshold, e.Learned, hasT = l.Threshold, true, true
		}
	}
	if !hasH {
		e.Horizon = DefaultHorizon
	}
	if !hasT {
		e.Threshold = DefaultThreshold
	}
	if !hasC {
		e.Confidence = DefaultConfidence
	}
	if !hasA {
		e.ByAddress = true
	}
	return e
}

// For gives the settings of an entity of a domain, by the probability of each
// class (in the order of Classes). Without classes, domain and global decide.
func (s *Settings) For(domain wire.Kind, classes []float64) Effective {
	t := s.table
	if len(classes) == len(Classes) {
		best := 0
		for i, p := range classes {
			if p > classes[best] {
				best = i
			}
		}
		if l := &t.levels[t.ofClass[best]]; l.own && classes[best] >= l.eff.Confidence {
			return l.eff
		}
		bt, bp := -1, 0.0
		for k, m := range t.members {
			p := 0.0
			for _, c := range m {
				p += classes[c]
			}
			if p > bp {
				bt, bp = k, p
			}
		}
		if bt >= 0 {
			if l := &t.levels[t.types[bt]]; l.own && bp >= l.eff.Confidence {
				return l.eff
			}
		}
		if domain == wire.Unknown {
			var d [4]float64
			for i, p := range classes {
				d[Classes[i].Kind] += p
			}
			for k := wire.Ground; k <= wire.Air; k++ {
				if d[k] >= t.levels[domainLevel(k)].eff.Confidence {
					domain = k
				}
			}
		}
	}
	if domain >= wire.Ground && domain <= wire.Air {
		if l := &t.levels[domainLevel(domain)]; l.own {
			return l.eff
		}
	}
	return t.levels[0].eff
}

// Level gives the settings of one level by name, as "type:small_boats".
func (s *Settings) Level(name string) (Effective, bool) {
	for i := range s.table.levels {
		if s.table.levels[i].name == name {
			return s.table.levels[i].eff, true
		}
	}
	return Effective{}, false
}

// Levels lists the names of all levels, from global to the classes.
func (s *Settings) Levels() []string {
	o := make([]string, len(s.table.levels))
	for i := range s.table.levels {
		o[i] = s.table.levels[i].name
	}
	return o
}

// Longest is the longest horizon of any level.
func (s *Settings) Longest() float64 { return s.table.most }

// chain lists the levels that an entity sure of these classes belongs to, from
// global down to the most specific that it is sure enough of.
func (s *Settings) chain(domain wire.Kind, classes []float64) []string {
	t := s.table
	o := []string{"global"}
	if domain >= wire.Ground && domain <= wire.Air {
		o = append(o, t.levels[domainLevel(domain)].name)
	}
	if len(classes) != len(Classes) {
		return o
	}
	best := 0
	for i, p := range classes {
		if p > classes[best] {
			best = i
		}
	}
	if k := t.typeOf[best]; k >= 0 {
		p := 0.0
		for _, c := range t.members[k] {
			p += classes[c]
		}
		l := &t.levels[t.types[k]]
		if p < l.eff.Confidence {
			return o
		}
		o = append(o, l.name)
	}
	if l := &t.levels[t.ofClass[best]]; classes[best] >= l.eff.Confidence {
		o = append(o, l.name)
	}
	return o
}

// Duration is a time in seconds, written as "90m", "12h", "2d" or "1d12h".
type Duration float64

var days = regexp.MustCompile(`([0-9.]+)d`)

func (d Duration) MarshalJSON() ([]byte, error) { return json.Marshal(d.String()) }

func (d *Duration) UnmarshalJSON(b []byte) error {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	switch v := v.(type) {
	case float64:
		*d = Duration(v)
		return nil
	case string:
		x, err := ParseDuration(v)
		*d = x
		return err
	}
	return fmt.Errorf("%s is no time such as \"12h\" or \"2d\"", b)
}

// ParseDuration reads a time such as "12h", "2d", "1d12h" or "90m".
func ParseDuration(s string) (Duration, error) {
	t := days.ReplaceAllStringFunc(strings.TrimSpace(s), func(x string) string {
		f, err := strconv.ParseFloat(strings.TrimSuffix(x, "d"), 64)
		if err != nil {
			return x
		}
		return strconv.FormatFloat(f*24, 'f', -1, 64) + "h"
	})
	v, err := time.ParseDuration(t)
	if err != nil {
		return 0, fmt.Errorf("%q is no time such as 12h or 2d", s)
	}
	return Duration(v.Seconds()), nil
}

func (d Duration) String() string {
	s := float64(d)
	switch {
	case s >= 86400 && math.Mod(s, 86400) == 0:
		return fmt.Sprintf("%gd", s/86400)
	case s >= 3600 && math.Mod(s, 3600) == 0:
		return fmt.Sprintf("%gh", s/3600)
	case s >= 60 && math.Mod(s, 60) == 0:
		return fmt.Sprintf("%gm", s/60)
	}
	return fmt.Sprintf("%gs", s)
}

// logit is the log odds of a probability.
func logit(p float64) float64 { return math.Log(p / (1 - p)) }

// Configure gives the graph its settings.
func (g *Graph) Configure(s *Settings) {
	g.Settings = s
	g.Forget = s.table.levels[0].eff.Horizon
	g.byClass = false
	for _, l := range s.table.levels {
		if l.own && strings.HasPrefix(l.name, "type:") || l.own && strings.HasPrefix(l.name, "class:") {
			g.byClass = true // beliefs about the class matter
		}
	}
	g.Resettle()
}

// give lets a node go by settings.
func (g *Graph) give(n *Node, e Effective) {
	if n.set == e {
		return
	}
	n.set = e
	n.bias = g.L.Join - logit(e.Threshold)
	if n.ent != nil {
		n.ent.touch()
	}
}

// Resettle gives every node the settings of the entity it is in now, by what
// is known of that entity's class: as the fusion grows sure of what something
// is, the settings of its class take over.
func (g *Graph) Resettle() {
	for e := range g.Entities {
		if len(e.Nodes) == 0 {
			continue
		}
		var c []float64
		if g.byClass {
			c = g.Beliefs(e).Class
		}
		set := g.Settings.For(e.Domain(), c)
		for _, n := range e.Nodes {
			g.give(n, set)
		}
	}
}

// configure gives the engine its own copy of the settings, with the global
// horizon of Config.Forget if set, and a tuner unless learning is off.
func (e *Engine) configure() {
	set := e.Config.Settings
	if set == nil {
		set = DefaultSettings()
	}
	set = set.Clone()
	if e.Forget > 0 {
		if err := set.SetHorizon(e.Forget); err != nil {
			panic(err)
		}
	}
	if !set.Learn.Off && !e.OnlyPieces {
		e.tuner = NewTuner(set, e.Tuned)
	}
	e.Graph.Configure(set)
}

// Tuner is what learns settings, or nil.
func (e *Engine) Tuner() *Tuner { return e.tuner }

// keepUp learns from what has settled and moves the window, after a round.
func (e *Engine) keepUp() {
	g := e.Graph
	if e.tuner != nil && e.tuner.Run(g, e.now) {
		g.Configure(g.Settings) // the nodes take the new settings in the next round
	}
	g.sleepy = g.sleepy[:0]
	if w := g.Settings.Window; !w.Off && e.now >= e.slideAt {
		if e.slideAt > 0 {
			e.slide()
		}
		e.slideAt = e.now + float64(w.Every)
	}
}

// Slept is how many entities left the working set, and how many dormant
// addresses were heard again.
func (e *Engine) Slept() (slept, woken int) { return e.slept, e.Graph.woken }
