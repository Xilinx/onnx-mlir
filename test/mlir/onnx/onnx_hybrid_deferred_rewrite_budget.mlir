// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-hybrid-transform="max-num-rewrites-offset=1 max-num-rewrites-multiplier=0" %s | FileCheck %s
// RUN: onnx-mlir-opt --mlir-disable-threading --onnx-hybrid-transform="max-num-rewrites-offset=0 max-num-rewrites-multiplier=0" %s 2>&1 | FileCheck %s --check-prefixes=LIMIT,CHECK

// LIMIT: Warning: onnx-hybrid-transform didn't converge with max-num-rewrites-offset=0

// Independent initializer users can all be captured while the ordinary
// optimizer is limited to one successful rewrite per iteration.
// CHECK-LABEL: func.func @independent_initializer_users
// CHECK-COUNT-11: "onnx.DeferredFoldable"
// CHECK: return
func.func @independent_initializer_users() -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2xf32>
  %0 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %1 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %2 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %3 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %4 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %5 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %6 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %7 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %8 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %9 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  %10 = "onnx.Neg"(%source) : (tensor<2xf32>) -> tensor<2xf32>
  return %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10 : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
}

// A deferred operand queues the Add for formation. Its runtime operand keeps
// the Add outside a deferred body even when the ordinary rewrite limit is hit.
// CHECK-LABEL: func.func @runtime_add(
// CHECK: %[[SOURCE:[^ ]+]] = "onnx.InitializerSource"
// CHECK-NEXT: %[[SUM:[^ ]+]] = "onnx.Add"(%arg0, %[[SOURCE]])
// CHECK-NEXT: return %[[SUM]]
func.func @runtime_add(%input: tensor<2xf32>) -> tensor<2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2xf32>
  %sum = "onnx.Add"(%input, %source) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %sum : tensor<2xf32>
}
