/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package rm

import (
	"math/big"
	"sync"

	"github.com/NVIDIA/go-gpuallocator/gpuallocator"
	"k8s.io/klog/v2"
)

// maxBestEffortWork bounds the work done by the best-effort policy, in units of
// one GPU pair score. The kubelet calls GetPreferredAllocation synchronously
// with no timeout, so an unbounded search stalls every pod on the node. 60M
// units measured at roughly 1.5 seconds.
const maxBestEffortWork = 60_000_000

// bestEffortPartitionOverhead is the measured cost of enumerating one
// partition, in units of one GPU pair score.
const bestEffortPartitionOverhead = 20

// loggedFallbacks records the (available, size) pairs already warned about, so
// a busy node logs the fallback once instead of on every allocation.
var loggedFallbacks sync.Map

// alignedAllocationPolicy returns the best-effort policy when its search over
// numAvailable devices for sets of the given size is tractable, and the
// simple policy otherwise. The simple policy is not topology-aware.
func alignedAllocationPolicy(numAvailable, size int) gpuallocator.Policy {
	work := bestEffortWork(numAvailable, size)
	if work.Cmp(big.NewInt(maxBestEffortWork)) <= 0 {
		return gpuallocator.NewBestEffortPolicy()
	}
	if _, logged := loggedFallbacks.LoadOrStore([2]int{numAvailable, size}, true); !logged {
		klog.Warningf("Using the simple allocation policy for requests of %d of %d available devices: "+
			"the best-effort policy would enumerate %s partitions and block the kubelet for a long time; "+
			"these allocations will not be topology-aware", size, numAvailable, bestEffortPartitionCount(numAvailable, size))
	}
	return gpuallocator.NewSimplePolicy()
}

// bestEffortWork estimates the cost of a best-effort allocation, in units of
// one GPU pair score: every partition costs a fixed overhead plus scoring each
// pair within each of its sets.
func bestEffortWork(numAvailable, size int) *big.Int {
	sets := 1
	if size > 0 {
		sets = (numAvailable + size - 1) / size
	}
	perPartition := int64(bestEffortPartitionOverhead + sets*size*(size-1)/2)
	return new(big.Int).Mul(bestEffortPartitionCount(numAvailable, size), big.NewInt(perPartition))
}

// bestEffortPartitionCount returns the number of partitions the best-effort
// policy enumerates. It pads the devices up to a multiple of size and only
// considers partitions that keep all of the padding in a single set.
func bestEffortPartitionCount(numAvailable, size int) *big.Int {
	switch {
	case size <= 0 || size > numAvailable:
		return big.NewInt(0)
	case size == 1:
		return big.NewInt(int64(numAvailable))
	}

	sets := (numAvailable + size - 1) / size
	padding := sets*size - numAvailable
	divisor := new(big.Int).Exp(factorial(size), big.NewInt(int64(sets-1)), nil)
	divisor.Mul(divisor, factorial(sets-1))
	if padding == 0 {
		// All sets are interchangeable, so the last set's ordering is divided out too.
		divisor.Mul(divisor, factorial(size))
		divisor.Mul(divisor, big.NewInt(int64(sets)))
	} else {
		divisor.Mul(divisor, factorial(size-padding))
	}
	return new(big.Int).Quo(factorial(numAvailable), divisor)
}

func factorial(n int) *big.Int {
	return new(big.Int).MulRange(1, int64(n))
}
