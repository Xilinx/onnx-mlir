// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --canonicalize-with-rn %s | FileCheck %s

// The outer Adds share a constant. Neither constant inside the deferred body
// is commoned, even though the body uses identical values.
// CHECK-LABEL: func.func @shared_outer_constant(
// CHECK: %[[SHARED:[^ ]+]] = onnx.Constant dense<2.000000e+00>
// CHECK-NOT: onnx.Constant
// CHECK: %[[LEFT:[^ ]+]] = "onnx.Add"(%arg0, %[[SHARED]])
// CHECK-NOT: onnx.Constant
// CHECK: %[[RIGHT:[^ ]+]] = "onnx.Add"(%arg1, %[[SHARED]])
// CHECK: %[[DEFERRED:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[C0:[^ ]+]] = onnx.Constant dense<3.000000e+00>
// CHECK-NEXT: %[[C1:[^ ]+]] = onnx.Constant dense<3.000000e+00>
// CHECK: %[[A:[^ ]+]] = "onnx.Add"({{[^,]+}}, %[[C0]])
// CHECK: %[[B:[^ ]+]] = "onnx.Add"(%[[A]], %[[C1]])
// CHECK: onnx.Yield %[[B]]
// CHECK: return %[[LEFT]], %[[RIGHT]], %[[DEFERRED]]
func.func @shared_outer_constant(%x: tensor<2xf32>, %y: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<2xf32>) {
  %c0 = onnx.Constant dense<2.0> : tensor<2xf32>
  %c1 = onnx.Constant dense<2.0> : tensor<2xf32>
  %a = "onnx.Add"(%x, %c0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %b = "onnx.Add"(%y, %c1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2xf32>
  %w = "onnx.DeferredFoldable"(%source) ({
  ^bb0(%arg: tensor<2xf32>):
    %inner0 = onnx.Constant dense<3.0> : tensor<2xf32>
    %inner1 = onnx.Constant dense<3.0> : tensor<2xf32>
    %left = "onnx.Add"(%arg, %inner0) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %right = "onnx.Add"(%left, %inner1) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    onnx.Yield %right : tensor<2xf32>
  }) : (tensor<2xf32>) -> tensor<2xf32>
  return %a, %b, %w : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>
}
