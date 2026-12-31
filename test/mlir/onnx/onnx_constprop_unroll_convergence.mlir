// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates
// SPDX-License-Identifier: Apache-2.0

// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s

// Unrolling adds new operations to be visited by subsequent outer scans.
func.func @test_loop_unroll_long_constant_chain(%input: tensor<1xf32>) -> tensor<1xf32> {
  %trip = onnx.Constant dense<21> : tensor<i64>
  %none = "onnx.NoValue"() {value} : () -> none
  %result = "onnx.Loop"(%trip, %none, %input) ({
  ^bb0(%iteration: tensor<i64>, %condition: tensor<i1>, %state: tensor<1xf32>):
    %one = onnx.Constant dense<1.0> : tensor<1xf32>
    %two = "onnx.Add"(%one, %one) : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    %next = "onnx.Add"(%state, %two) : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
    onnx.Yield %condition, %next : tensor<i1>, tensor<1xf32>
  }) : (tensor<i64>, none, tensor<1xf32>) -> tensor<1xf32>
  return %result : tensor<1xf32>
}

// CHECK-LABEL: func.func @test_loop_unroll_long_constant_chain
// CHECK-SAME: (%[[INPUT:.*]]: tensor<1xf32>)
// CHECK-NEXT: %[[OFFSET:.*]] = onnx.Constant dense<4.200000e+01> : tensor<1xf32>
// CHECK-NEXT: %[[SUM:.*]] = "onnx.Add"(%[[INPUT]], %[[OFFSET]])
// CHECK-NEXT: return %[[SUM]] : tensor<1xf32>
