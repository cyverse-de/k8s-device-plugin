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

	"github.com/NVIDIA/go-gpuallocator/gpuallocator"
	"k8s.io/klog/v2"
)

// maxBestEffortPartitions bounds the search done by the best-effort policy,
// which scores every partition of the available devices. The kubelet calls
// GetPreferredAllocation synchronously with no timeout, so an unbounded search
// stalls every pod on the node. 5M partitions takes roughly two seconds.
const maxBestEffortPartitions = 5_000_000

// alignedAllocationPolicy returns the best-effort policy when its search over
// numAvailable devices for sets of the given size is tractable, and the
// simple policy otherwise.
func alignedAllocationPolicy(numAvailable, size int) gpuallocator.Policy {
	partitions := bestEffortPartitionCount(numAvailable, size)
	if partitions.Cmp(big.NewInt(maxBestEffortPartitions)) > 0 {
		klog.Warningf("Using the simple allocation policy for a request of %d of %d available devices: "+
			"the best-effort policy would score %s partitions, which would block the kubelet for a long time; "+
			"the allocation will not be topology-aware", size, numAvailable, partitions)
		return gpuallocator.NewSimplePolicy()
	}
	return gpuallocator.NewBestEffortPolicy()
}

// bestEffortPartitionCount returns the number of partitions the best-effort
// policy scores: the ways to split numAvailable devices, padded up to a
// multiple of size, into unordered sets of that size.
func bestEffortPartitionCount(numAvailable, size int) *big.Int {
	if size <= 1 || numAvailable <= size {
		return big.NewInt(1)
	}
	sets := (numAvailable + size - 1) / size
	count := new(big.Int).MulRange(1, int64(sets*size))
	sizeFactorial := new(big.Int).MulRange(1, int64(size))
	divisor := new(big.Int).Exp(sizeFactorial, big.NewInt(int64(sets)), nil)
	divisor.Mul(divisor, new(big.Int).MulRange(1, int64(sets)))
	return count.Quo(count, divisor)
}
