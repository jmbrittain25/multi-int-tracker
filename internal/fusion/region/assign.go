package region

import (
	"hash/fnv"
	"slices"
)

// Owner is the replica that should own a cell: the one whose hash together
// with the cell is highest (rendezvous hashing). When a replica comes or goes,
// only the cells that it gains or loses move.
func Owner(cell string, replicas []string) string {
	best, owner := uint64(0), ""
	for _, r := range replicas {
		h := fnv.New64a()
		h.Write([]byte(cell))
		h.Write([]byte{0})
		h.Write([]byte(r))
		// Mixed once more: FNV alone spreads short keys that differ at the end
		// unevenly.
		v := mix(h.Sum64())
		if v > best || v == best && r < owner {
			best, owner = v, r
		}
	}
	return owner
}

func mix(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}

// Assign gives each cell its owner among the replicas.
func Assign(cells, replicas []string) map[string]string {
	rs := slices.Clone(replicas)
	slices.Sort(rs)
	o := map[string]string{}
	for _, c := range cells {
		o[c] = Owner(c, rs)
	}
	return o
}
