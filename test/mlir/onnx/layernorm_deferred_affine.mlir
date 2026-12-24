// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt --canonicalize --onnx-form-deferred-foldable-expressions %s | FileCheck %s --implicit-check-not='"onnx.Mul"' --implicit-check-not='"onnx.Add"'

// CHECK-LABEL: func.func @layernorm_deferred_affine(
// CHECK-DAG: %[[SCALE:[^ ]+]] = "onnx.InitializerSource"{{.*}}name = "scale"
// CHECK-DAG: %[[BIAS:[^ ]+]] = "onnx.InitializerSource"{{.*}}name = "bias"
// CHECK-DAG: %[[NORM_SCALE:[^ ]+]] = "onnx.DeferredFoldable"(%[[SCALE]]
// CHECK-DAG: %[[NORM_BIAS:[^ ]+]] = "onnx.DeferredFoldable"(%[[BIAS]]
// CHECK: "onnx.LayerNormalization"(%arg0, %[[NORM_SCALE]], %[[NORM_BIAS]])
func.func @layernorm_deferred_affine(%input: tensor<1x8x8x4xf32>) -> tensor<1x4x8x8xf32> {
  %ones = onnx.Constant dense<1.0> : tensor<4xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %scale = "onnx.InitializerSource"() {kind = "onnx_model", name = "scale", path = "unread.onnx", scope = []} : () -> tensor<4x1x1xf32>
  %bias = "onnx.InitializerSource"() {kind = "onnx_model", name = "bias", path = "unread.onnx", scope = []} : () -> tensor<4x1x1xf32>
  %norm:3 = "onnx.LayerNormalization"(%input, %ones, %none) {axis = 3 : si64, epsilon = 1.0E-5 : f32, stash_type = 1 : si64} : (tensor<1x8x8x4xf32>, tensor<4xf32>, none) -> (tensor<1x8x8x4xf32>, none, none)
  %nchw = "onnx.Transpose"(%norm#0) {perm = [0, 3, 1, 2]} : (tensor<1x8x8x4xf32>) -> tensor<1x4x8x8xf32>
  %scaled = "onnx.Mul"(%nchw, %scale) : (tensor<1x4x8x8xf32>, tensor<4x1x1xf32>) -> tensor<1x4x8x8xf32>
  %biased = "onnx.Add"(%scaled, %bias) : (tensor<1x4x8x8xf32>, tensor<4x1x1xf32>) -> tensor<1x4x8x8xf32>
  return %biased : tensor<1x4x8x8xf32>
}
