//go:build !linux

package lab

import "time"

// threadNanos is the CPU time of the calling thread.
func threadNanos() time.Duration { return threadCPU() }
