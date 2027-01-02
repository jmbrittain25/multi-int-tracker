package lab

import (
	"syscall"
	"time"
	"unsafe"
)

// threadNanos is the CPU time of the calling thread, to the nanosecond
// (clock_gettime with CLOCK_THREAD_CPUTIME_ID), where threadCPU knows only
// microseconds.
func threadNanos() time.Duration {
	var ts syscall.Timespec
	if _, _, e := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 3, uintptr(unsafe.Pointer(&ts)), 0); e != 0 {
		return threadCPU()
	}
	return time.Duration(ts.Nano())
}
