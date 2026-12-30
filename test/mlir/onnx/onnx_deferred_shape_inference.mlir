// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --shape-inference %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="constant-propagation=false" %s | FileCheck %s

// ConstProp needs the default permutation even when the yielded type is known.
// CHECK-LABEL: func.func @infer_default_permutation()
// CHECK: %[[DEFERRED:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[TRANSPOSE:[^ ]+]] = "onnx.Transpose"{{.*}} {perm = [1, 0]}
// CHECK: onnx.Yield %[[TRANSPOSE]] : tensor<3x2xf32>
// CHECK: return %[[DEFERRED]]
func.func @infer_default_permutation() -> tensor<3x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2x3xf32>
  %transposed = "onnx.DeferredFoldable"(%w) ({
  ^bb0(%arg: tensor<2x3xf32>):
    %t = "onnx.Transpose"(%arg) : (tensor<2x3xf32>) -> tensor<3x2xf32>
    onnx.Yield %t : tensor<3x2xf32>
  }) : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %transposed : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @refine_result() -> tensor<3x2xf32>
// CHECK: %[[DEFERRED:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[TRANSPOSE:[^ ]+]] = "onnx.Transpose"{{.*}} {perm = [1, 0]}
// CHECK: onnx.Yield %[[TRANSPOSE]] : tensor<3x2xf32>
// CHECK: }) : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK: return %[[DEFERRED]] : tensor<3x2xf32>
func.func @refine_result() -> tensor<?x?xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2x3xf32>
  %transposed = "onnx.DeferredFoldable"(%w) ({
  ^bb0(%arg: tensor<2x3xf32>):
    %t = "onnx.Transpose"(%arg) : (tensor<2x3xf32>) -> tensor<?x?xf32>
    onnx.Yield %t : tensor<?x?xf32>
  }) : (tensor<2x3xf32>) -> tensor<?x?xf32>
  return %transposed : tensor<?x?xf32>
}
