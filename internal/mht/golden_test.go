package mht

import (
	"crypto/sha256"
	"fmt"
	"strings"
	"testing"
)

// With none of the settings for noise, the tracker writes exactly the points
// that it wrote before they were added (hashes from a run of commit 373fb13),
// also when Sample listens.
func TestSamePointsAsBefore(t *testing.T) {
	want := map[uint64]string{
		4: "0a18c93eb61cc7ad19b81fd3dc3f2b9f1effc3f34c0db97545e8fa06c843480f",
		5: "792ea6aac4d7c643642975f1685c8e53749981e5b2134d98039a8c33480c5c50",
	}
	for seed, h := range want {
		for _, listen := range []bool{false, true} {
			s := busy(seed)
			tr := mhtOf(t, Config{Clutter: 1})
			samples := 0
			if listen {
				tr.Sample = func(Load) { samples++ }
			}
			got := fmt.Sprintf("%x", sha256.Sum256([]byte(strings.Join(encode(t, run(tr, s.items)), "\n"))))
			if got != h {
				t.Errorf("scene %d, sampled %v: the points differ from before", seed, listen)
			}
			if listen && samples == 0 {
				t.Errorf("scene %d: no samples", seed)
			}
		}
	}
}
