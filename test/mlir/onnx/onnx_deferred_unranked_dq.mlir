// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false recomposition=false" %s | FileCheck %s

// Capture the transposition on the integer side of the DQ before the
// importer has inferred the result shape.
// CHECK-LABEL: func.func @unranked_weight(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: ^bb0(%[[DATA:[^:]+]]: tensor<1x128x256xi8>,
// CHECK: %[[TRANSPOSED:[^ ]+]] = "onnx.Transpose"(%[[DATA]]) {perm = [0, 2, 1]}
// CHECK-SAME: -> tensor<*xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[TRANSPOSED]],
// CHECK: onnx.Yield %[[DQ]] : tensor<*xf32>
// CHECK: return %[[RESULT]] : tensor<*xf32>
func.func @unranked_weight() -> tensor<*xf32> {
  %weight = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<1x128x256xi8>
  %scale = onnx.Constant dense<0.0625> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%weight, %scale, %zero) {axis = 1 : si64} : (tensor<1x128x256xi8>, tensor<f32>, tensor<i8>) -> tensor<*xf32>
  %res = "onnx.Transpose"(%dq) {perm = [0, 2, 1]} : (tensor<*xf32>) -> tensor<*xf32>
  return %res : tensor<*xf32>
}
