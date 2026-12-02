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

	"github.com/NVIDIA/go-gpuallocator/gpuallocator"
	"github.com/stretchr/testify/require"
)

// The expected counts match the number of callbacks made by the vendored
// best-effort policy's partition iterator for the same inputs.
func TestBestEffortPartitionCount(t *testing.T) {
	testCases := []struct {
		numAvailable int
		size         int
		expected     string
	}{
		{numAvailable: 4, size: 0, expected: "0"},
		{numAvailable: 1, size: 2, expected: "0"},
		{numAvailable: 24, size: 1, expected: "24"},
		{numAvailable: 2, size: 2, expected: "1"},
		{numAvailable: 4, size: 2, expected: "3"},
		{numAvailable: 5, size: 2, expected: "15"},
		{numAvailable: 6, size: 3, expected: "10"},
		{numAvailable: 7, size: 3, expected: "70"},
		{numAvailable: 9, size: 4, expected: "315"},
		{numAvailable: 10, size: 4, expected: "1575"},
		{numAvailable: 12, size: 5, expected: "8316"},
		{numAvailable: 13, size: 4, expected: "75075"},
		{numAvailable: 14, size: 4, expected: "525525"},
		{numAvailable: 16, size: 2, expected: "2027025"},
		{numAvailable: 16, size: 3, expected: "22422400"},
		{numAvailable: 24, size: 12, expected: "1352078"},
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
		{numAvailable: 24, size: 1, expectBestEffort: true},
		{numAvailable: 14, size: 4, expectBestEffort: true},
		{numAvailable: 16, size: 2, expectBestEffort: true},
		{numAvailable: 20, size: 10, expectBestEffort: true},
		{numAvailable: 24, size: 24, expectBestEffort: true},
		{numAvailable: 16, size: 3, expectBestEffort: false},
		{numAvailable: 16, size: 4, expectBestEffort: false},
		{numAvailable: 18, size: 6, expectBestEffort: false},
		{numAvailable: 24, size: 2, expectBestEffort: false},
		{numAvailable: 24, size: 12, expectBestEffort: false},
	}

	for _, tc := range testCases {
		t.Run(fmt.Sprintf("%d-of-%d", tc.size, tc.numAvailable), func(t *testing.T) {
			policy := alignedAllocationPolicy(tc.numAvailable, tc.size)
			if tc.expectBestEffort {
				require.IsType(t, gpuallocator.NewBestEffortPolicy(), policy)
			} else {
				require.IsType(t, gpuallocator.NewSimplePolicy(), policy)
			}
		})
	}
}

func TestAlignedAllocationPolicyHonoursRequiredDevices(t *testing.T) {
	devices := make([]*gpuallocator.Device, 24)
	for i := range devices {
		devices[i] = &gpuallocator.Device{Index: i}
		devices[i].UUID = fmt.Sprintf("GPU-%02d", i)
	}
	required := []*gpuallocator.Device{devices[5]}

	allocated := alignedAllocationPolicy(len(devices), 2).Allocate(devices, required, 2)

	require.Len(t, allocated, 2)
	require.Contains(t, allocated, devices[5])
}
