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
	"fmt"
	"testing"
	"time"

	"github.com/NVIDIA/go-gpuallocator/gpuallocator"
	"github.com/stretchr/testify/require"
)

func TestBestEffortPartitionCount(t *testing.T) {
	testCases := []struct {
		numAvailable int
		size         int
		expected     string
	}{
		{numAvailable: 24, size: 1, expected: "1"},
		{numAvailable: 2, size: 2, expected: "1"},
		{numAvailable: 1, size: 2, expected: "1"},
		{numAvailable: 4, size: 2, expected: "3"},
		{numAvailable: 5, size: 2, expected: "15"},
		{numAvailable: 8, size: 4, expected: "35"},
		{numAvailable: 16, size: 2, expected: "2027025"},
		{numAvailable: 16, size: 3, expected: "190590400"},
		{numAvailable: 24, size: 2, expected: "316234143225"},
	}

	for _, tc := range testCases {
		t.Run(fmt.Sprintf("%d-of-%d", tc.size, tc.numAvailable), func(t *testing.T) {
			require.Equal(t, tc.expected, bestEffortPartitionCount(tc.numAvailable, tc.size).String())
		})
	}
}

func TestAlignedAllocationPolicy(t *testing.T) {
	testCases := []struct {
		numAvailable     int
		size             int
		expectBestEffort bool
	}{
		{numAvailable: 4, size: 2, expectBestEffort: true},
		{numAvailable: 16, size: 2, expectBestEffort: true},
		{numAvailable: 16, size: 4, expectBestEffort: true},
		{numAvailable: 24, size: 1, expectBestEffort: true},
		{numAvailable: 16, size: 3, expectBestEffort: false},
		{numAvailable: 24, size: 2, expectBestEffort: false},
		{numAvailable: 24, size: 4, expectBestEffort: false},
	}

	for _, tc := range testCases {
		t.Run(fmt.Sprintf("%d-of-%d", tc.size, tc.numAvailable), func(t *testing.T) {
			policy := alignedAllocationPolicy(tc.numAvailable, tc.size)
			require.Equal(t, tc.expectBestEffort, fmt.Sprintf("%T", policy) == fmt.Sprintf("%T", gpuallocator.NewBestEffortPolicy()))
		})
	}
}

// A 2-of-24 request previously never returned, freezing the kubelet.
func TestAlignedAllocationPolicyLargeNodeReturnsQuickly(t *testing.T) {
	devices := make([]*gpuallocator.Device, 24)
	for i := range devices {
		devices[i] = &gpuallocator.Device{Index: i}
		devices[i].UUID = fmt.Sprintf("GPU-%02d", i)
	}
	required := []*gpuallocator.Device{devices[5]}

	start := time.Now()
	allocated := alignedAllocationPolicy(len(devices), 2).Allocate(devices, required, 2)

	require.Less(t, time.Since(start), 5*time.Second)
	require.Len(t, allocated, 2)
	require.Contains(t, allocated, devices[5])
}
