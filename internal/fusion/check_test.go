package fusion

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/jmbrittain25/multi-int-tracker/internal/feed"
	"github.com/jmbrittain25/multi-int-tracker/internal/geo"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

var testStart = time.Date(2027, 1, 4, 8, 0, 0, 0, time.UTC)

// vessel is a ship of the test, on a straight course over open sea.
type vessel struct {
	lon, lat      float64
	speed, course float64
}

// at is where it is after so many seconds.
func (v vessel) at(s float64) (lon, lat float64) {
	sin, cos := math.Sincos(v.course * geo.Deg)
	return geo.Step(v.lon, v.lat, v.speed*sin*s, v.speed*cos*s)
}

// watched puts into the checker what radar saw of a vessel over so many seconds,
// one look a minute, as one piece of the class named.
func watched(c *Checker, id string, v vessel, seconds float64, classID string) *Piece {
	p := &Piece{ID: id + "/0", Track: id, Kind: wire.Maritime, Speed: v.speed, done: true}
	sin, cos := math.Sincos(v.course * geo.Deg)
	for s := 0.0; s <= seconds; s += 60 {
		lon, lat := v.at(s)
		h := &Hit{ID: fmt.Sprintf("%s-%.0f", id, s), Sensor: "S", Mode: wire.Maritime,
			Obs: Obs{T: secondsAt(s), Lon: lon, Lat: lat, R: [3]float64{900, 0, 900}}}
		c.Detect(h)
		p.Hits = append(p.Hits, h)
		k := Kin{T: secondsAt(s), Lon: lon, Lat: lat, VE: v.speed * sin, VN: v.speed * cos}
		k.P[0][0], k.P[1][1], k.P[2][2], k.P[3][3] = 400, 400, 0.25, 0.25
		p.Path = append(p.Path, k)
		p.steps = append(p.steps, Step{k, k, within[wire.Maritime]})
	}
	p.Looks = GuessEvidence([]feed.Guess{{Name: classID, Prob: 1}}, 0.001)
	p.Ev = p.Looks
	p.Sides = []Side{{N: len(p.Hits)}}
	c.index([]*Piece{p})
	return p
}

func secondsAt(s float64) float64 { return float64(testStart.Unix()) + s }

// says is a self report of a vessel after so many seconds.
func says(address string, v vessel, s float64, edit func(*feed.Report)) *feed.Report {
	lon, lat := v.at(s)
	r := &feed.Report{System: "AIS", Address: address, Domain: "maritime", Speed: v.speed, Course: v.course,
		Position: feed.FromENU(lon, lat, 0, geo.Cov3{100, 0, 0, 100, 0, 100}), Type: "Cargo", Length: 190, Beam: 32}
	r.ID = fmt.Sprintf("rep-%s-%.0f", address, s)
	r.Collected = testStart.Add(time.Duration(s) * time.Second)
	if edit != nil {
		edit(r)
	}
	return r
}

// found returns the standing findings of a kind, by source.
func found(c *Checker, kind string) map[string]feed.Finding {
	o := map[string]feed.Finding{}
	for _, f := range c.Findings() {
		if f.Kind == kind && !f.Withdrawn {
			o[f.Source] = f
		}
	}
	return o
}

const hour = 3600.0

func TestFalsePositionIsFoundByRadar(t *testing.T) {
	c := NewChecker(nil)
	honest := vessel{33.0, 33.5, 7, 90}
	liar := vessel{33.0, 33.8, 7, 90}
	watched(c, "h", honest, 2*hour, "container_ship")
	watched(c, "l", liar, 2*hour, "container_ship")
	for s := 0.0; s <= 2*hour; s += 360 {
		c.Report(says("100", honest, s, nil))
		// The liar says it is five kilometres north of where radar sees it.
		c.Report(says("200", liar, s, func(r *feed.Report) {
			lon, lat := geo.Step(r.Position.Lon, r.Position.Lat, 0, 5000)
			r.Position = feed.FromENU(lon, lat, 0, geo.Cov3{100, 0, 0, 100, 0, 100})
		}))
	}
	c.Run(secondsAt(2*hour + judgeAfter + 1))
	bad := found(c, feed.FalsePosition)
	if _, ok := bad["AIS:200"]; !ok || len(bad) != 1 {
		t.Fatalf("false positions found: %v", bad)
	}
	if !strings.Contains(bad["AIS:200"].Detail, "south") {
		t.Errorf("does not say where radar sees it: %q", bad["AIS:200"].Detail)
	}
	if s := c.sources["self_reports/AIS:100"]; s.b[onPosition].unsound() > 0.05 {
		t.Errorf("the honest ship is doubted: %.2f", s.b[onPosition].unsound())
	}
}

func TestTwoThingsWithOneAddress(t *testing.T) {
	c := NewChecker(nil)
	a := vessel{33.0, 33.5, 6, 90}
	b := vessel{34.5, 33.5, 6, 270}
	watched(c, "a", a, hour, "container_ship")
	watched(c, "b", b, hour, "container_ship")
	for s := 0.0; s <= hour; s += 360 {
		c.Report(says("100", a, s, nil))
		c.Report(says("100", b, s+180, nil))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	if f, ok := found(c, feed.CopiedID)["AIS:100"]; !ok || f.Prob < 0.8 {
		t.Fatalf("copied address not found: %v", c.Findings())
	}
	if got := len(c.threads["AIS:100"]); got != 2 {
		t.Errorf("the address is in %d threads", got)
	}
}

func TestSameHullUnderAnotherAddress(t *testing.T) {
	c := NewChecker(nil)
	v := vessel{33.0, 33.5, 6, 90}
	watched(c, "v", v, 2*hour, "bulk_carrier")
	for s := 0.0; s < hour; s += 360 {
		c.Report(says("100", v, s, nil))
	}
	for s := hour + 120; s <= 2*hour; s += 360 {
		c.Report(says("999", v, s, nil))
	}
	c.Run(secondsAt(2*hour + judgeAfter + 1))
	f, ok := found(c, feed.IDChange)["AIS:999"]
	if !ok || f.Other != "AIS:100" {
		t.Fatalf("change of address not found: %v", c.Findings())
	}
	if got := c.stream("AIS:999"); got != "AIS:100" {
		t.Errorf("the new address files under %q", got)
	}
}

func TestFalseKindIsFoundByRadar(t *testing.T) {
	c := NewChecker(nil)
	honest := vessel{33.0, 33.5, 7, 90}
	liar := vessel{33.0, 33.9, 7, 90}
	watched(c, "h", honest, hour, "bulk_carrier")
	watched(c, "l", liar, hour, "container_ship")
	for s := 0.0; s <= hour; s += 360 {
		c.Report(says("100", honest, s, nil))
		c.Report(says("200", liar, s, func(r *feed.Report) { r.Type, r.Length, r.Beam = "Fishing", 24, 7 }))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	bad := found(c, feed.FalseType)
	if f, ok := bad["AIS:200"]; !ok || !strings.Contains(f.Detail, "container ship") || len(bad) != 1 {
		t.Fatalf("false kinds found: %v", bad)
	}
}

func TestTrustIsKept(t *testing.T) {
	c := NewChecker(nil)
	v := vessel{33.0, 33.5, 7, 90}
	watched(c, "v", v, hour, "container_ship")
	for s := 0.0; s <= hour; s += 360 {
		c.Report(says("200", v, s, func(r *feed.Report) {
			lon, lat := geo.Step(r.Position.Lon, r.Position.Lat, 0, 8000)
			r.Position = feed.FromENU(lon, lat, 0, geo.Cov3{100, 0, 0, 100, 0, 100})
		}))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	b, err := json.Marshal(c.State())
	if err != nil {
		t.Fatal(err)
	}
	before := new(TrustState)
	if err := json.Unmarshal(b, before); err != nil {
		t.Fatal(err)
	}
	next := NewChecker(before)
	s := next.sources["self_reports/AIS:200"]
	if s == nil || s.b[onPosition].unsound() < 0.9 {
		t.Fatalf("what was learned is lost: %+v", s)
	}
}

// What radar misses is no lie: a truck that reports from where radar sees other
// things and not it is doubted, but not accused.
func TestUnseenIsNotAccused(t *testing.T) {
	c := NewChecker(nil)
	other := vessel{36.0, 33.0, 20, 0}
	truck := vessel{36.2, 33.0, 22, 0}
	p := watched(c, "o", other, hour, "box_truck")
	p.Kind = wire.Ground
	for s := 0.0; s <= hour; s += 180 {
		c.Report(says("7", truck, s, func(r *feed.Report) {
			r.System, r.Domain, r.Type, r.Length, r.Beam = "FLEET", "ground", "Truck", 16, 2.5
		}))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	if bad := found(c, feed.FalsePosition); len(bad) != 0 {
		t.Fatalf("accused of false places: %v", bad)
	}
	if p := c.sources["self_reports/FLEET:7"].b[onPosition].unsound(); p < 0.9 {
		t.Errorf("not even doubted: %.2f", p)
	}
}

// A small boat beside a ship is not measured by the ship.
func TestBoatBesideShipKeepsItsKind(t *testing.T) {
	c := NewChecker(nil)
	ship := vessel{33.0, 33.5, 7, 90}
	boat := vessel{33.0, 33.50025, 7, 90} // alongside, 28 m north
	watched(c, "s", ship, hour, "bulk_carrier")
	for s := 0.0; s <= hour; s += 360 {
		c.Report(says("100", ship, s, func(r *feed.Report) { r.Length, r.Beam = 190, 32 }))
	}
	for s := 30.0; s <= hour; s += 720 {
		c.Report(says("200", boat, s, func(r *feed.Report) { r.Type, r.Length, r.Beam = "Fishing", 22, 7 }))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	if bad := found(c, feed.FalseType); len(bad) != 0 {
		t.Fatalf("false kinds found: %v", bad)
	}
}

func TestOldIsDropped(t *testing.T) {
	c := NewChecker(nil)
	v := vessel{33.0, 33.5, 7, 90}
	watched(c, "v", v, hour, "container_ship")
	for s := 0.0; s <= hour; s += 360 {
		c.Report(says("100", v, s, nil))
	}
	c.Run(secondsAt(hour + judgeAfter + 1))
	if len(c.radar.pieces) == 0 || len(c.best) == 0 {
		t.Fatal("nothing to judge by")
	}
	c.prune(secondsAt(8 * hour))
	th := c.byKey["AIS:100"]
	if len(c.radar.pieces) != 0 || len(c.radar.looked) != 0 || len(c.stamps) != 0 || len(c.best) != 0 || len(th.support) != 0 || len(th.stamps) != 1 {
		t.Errorf("kept: %d pieces, %d looks, %d stamps, %d held, %d of the thread", len(c.radar.pieces), len(c.radar.looked), len(c.stamps), len(c.best), len(th.stamps))
	}
}

// changed has a ship report under one address for an hour and then under
// another, with radar on it for as long as radar lasts, and the new address go
// on reporting until the end.
func changed(radar, end float64) *Checker {
	c := NewChecker(nil)
	v := vessel{33.0, 33.5, 6, 90}
	watched(c, "v", v, radar, "bulk_carrier")
	for s := 0.0; s < hour; s += 360 {
		c.Report(says("100", v, s, nil))
	}
	for s := hour + 120; s <= 2*hour; s += 360 {
		c.Report(says("999", v, s, nil))
	}
	c.Run(secondsAt(2*hour + judgeAfter + 1))
	for s := 2*hour + 240; s <= end; s += 360 {
		c.Report(says("999", v, s, nil))
		c.Run(secondsAt(s + judgeAfter + 1))
	}
	return c
}

// The reports that follow a change of address do not earn back the trust in
// the identity of either address.
func TestChangedAddressLeavesALastingMark(t *testing.T) {
	c := changed(2*hour, 8*hour)
	if _, ok := found(c, feed.IDChange)["AIS:999"]; !ok {
		t.Fatalf("change of address not found: %v", c.Findings())
	}
	for _, a := range []string{"AIS:100", "AIS:999"} {
		if p := c.unsound(feed.SelfReports, a, onIdentity); p < 0.85 {
			t.Errorf("%s: identity is doubted only %.2f after 6 hours of steady reports", a, p)
		}
	}
	// One thing under two addresses counts once in the feed.
	p, n := c.share(feed.SelfReports, onIdentity)
	if n != 1 || p < (priorUnsound*priorWeight+0.85)/(priorWeight+1) {
		t.Errorf("share of unsound identities %.3f of %.0f", p, n)
	}
	b, err := json.Marshal(c.State())
	if err != nil {
		t.Fatal(err)
	}
	before := new(TrustState)
	if err := json.Unmarshal(b, before); err != nil {
		t.Fatal(err)
	}
	if p := NewChecker(before).unsound(feed.SelfReports, "AIS:999", onIdentity); p < 0.85 {
		t.Errorf("the mark is lost from one run to the next: %.2f", p)
	}
}

// Radar that holds the thing from report to report wears the mark down, slowly.
func TestRadarWearsTheMarkDown(t *testing.T) {
	alone := changed(2*hour, 8*hour).unsound(feed.SelfReports, "AIS:999", onIdentity)
	held := changed(8*hour, 8*hour).unsound(feed.SelfReports, "AIS:999", onIdentity)
	if held >= alone-0.05 || held < 0.6 {
		t.Errorf("identity doubted %.3f with radar on it, %.3f without", held, alone)
	}
}
