// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false recomposition=false" %s | FileCheck %s

// The stored tensor supplies the rank for the implicit reverse permutation
// before the importer has inferred the DQ result shape.
// CHECK-LABEL: func.func @onnx_transpose(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: ^bb0(%[[WEIGHTS:[^:]+]]: tensor<2x3xi8>, %[[SCALE:[^:]+]]: tensor<2xf32>, %[[ZERO:[^:]+]]: tensor<2xi8>)
// CHECK: %[[CODES:[^ ]+]] = "onnx.Transpose"(%[[WEIGHTS]])
// CHECK-SAME: -> tensor<*xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[CODES]], %[[SCALE]], %[[ZERO]])
// CHECK-SAME: axis = 1 : si64
// CHECK: onnx.Yield %[[DQ]] : tensor<*xf32>
// CHECK: return %[[RESULT]] : tensor<*xf32>
func.func @onnx_transpose() -> tensor<*xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2x3xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zero = onnx.Constant dense<[3, -2]> : tensor<2xi8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = -2 : si64} : (tensor<2x3xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<*xf32>
  %res = "onnx.Transpose"(%dq) : (tensor<*xf32>) -> tensor<*xf32>
  return %res : tensor<*xf32>
}

// A TOSA permutation can be a constant captured outside the body.
// CHECK-LABEL: func.func @tosa_transpose(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: ^bb0(%[[WEIGHTS:[^:]+]]: tensor<2x3xi8>, %[[SCALE:[^:]+]]: tensor<2xf32>, %[[ZERO:[^:]+]]: tensor<2xi8>, %[[PERM:[^:]+]]: tensor<2xi32>)
// CHECK: %[[CODES:[^ ]+]] = tosa.transpose %[[WEIGHTS]], %[[PERM]]
// CHECK-SAME: -> tensor<3x2xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[CODES]], %[[SCALE]], %[[ZERO]])
// CHECK-SAME: axis = 1 : si64
// CHECK: onnx.Yield %[[DQ]] : tensor<3x2xf32>
// CHECK: return %[[RESULT]] : tensor<3x2xf32>
func.func @tosa_transpose() -> tensor<3x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2x3xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zero = onnx.Constant dense<[3, -2]> : tensor<2xi8>
  %perm = arith.constant dense<[1, 0]> : tensor<2xi32>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 0 : si64} : (tensor<2x3xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x3xf32>
  %res = tosa.transpose %dq, %perm : (tensor<2x3xf32>, tensor<2xi32>) -> tensor<3x2xf32>
  return %res : tensor<3x2xf32>
}

// Equal extents keep the wrong axis type-correct. A three-axis rotation
// distinguishes the input-to-output axis mapping from its inverse.
// CHECK-LABEL: func.func @rotate_per_axis(
// CHECK: ^bb0(%[[WEIGHTS:[^:]+]]: tensor<2x2x2xi8>, %[[SCALE:[^:]+]]: tensor<2xf32>, %[[ZERO:[^:]+]]: tensor<2xi8>)
// CHECK: %[[STORED:[^ ]+]] = "onnx.Transpose"(%[[WEIGHTS]]) {perm = [1, 2, 0]}
// CHECK-SAME: -> tensor<2x2x2xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[STORED]], %[[SCALE]], %[[ZERO]])
// CHECK-SAME: axis = 2 : si64
// CHECK: onnx.Yield %[[DQ]]
func.func @rotate_per_axis() -> tensor<2x2x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2x2x2xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zero = onnx.Constant dense<[3, -2]> : tensor<2xi8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 0 : si64} : (tensor<2x2x2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x2x2xf32>
  %res = "onnx.Transpose"(%dq) {perm = [1, 2, 0]} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  return %res : tensor<2x2x2xf32>
}

// QuantTypes can encode an output Q in the Transpose result type. Keep
// that conversion on the Transpose and leave the DQ result floating-point.
// CHECK-LABEL: func.func @transpose_with_quantized_result(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK-SAME: axis = 0 : si64
// CHECK-SAME: -> tensor<2x3xf32>
// CHECK: %[[TRANSPOSE:[^ ]+]] = "onnx.Transpose"(%[[DQ]]) {perm = [1, 0]}
// CHECK-SAME: -> tensor<3x2x!quant.uniform<i8:f32, 5.000000e-01>>
// CHECK: onnx.Yield %[[TRANSPOSE]]
// CHECK: return %[[RESULT]]
func.func @transpose_with_quantized_result() -> tensor<3x2x!quant.uniform<i8:f32, 0.5>> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2x3xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zero = onnx.Constant dense<[3, -2]> : tensor<2xi8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 0 : si64} : (tensor<2x3xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2x3xf32>
  %res = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x3xf32>) -> tensor<3x2x!quant.uniform<i8:f32, 0.5>>
  return %res : tensor<3x2x!quant.uniform<i8:f32, 0.5>>
}

// A blocked DQ needs its parameter tensors transposed along with its input.
// CHECK-LABEL: func.func @blocked_transpose(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK-SAME: axis = 1 : si64, block_size = 2 : si64
// CHECK: %[[TRANSPOSED:[^ ]+]] = "onnx.Transpose"(%[[DQ]]) {perm = [1, 0]}
// CHECK: onnx.Yield %[[TRANSPOSED]] : tensor<3x2xf32>
// CHECK: return %[[RESULT]] : tensor<3x2xf32>
func.func @blocked_transpose() -> tensor<3x2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<2x3xi8>
  %scale = onnx.Constant dense<[[0.5, 0.25], [0.75, 0.125]]> : tensor<2x2xf32>
  %zero = onnx.Constant dense<0> : tensor<2x2xi8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 1 : si64, block_size = 2 : si64} : (tensor<2x3xi8>, tensor<2x2xf32>, tensor<2x2xi8>) -> tensor<2x3xf32>
  %res = "onnx.Transpose"(%dq) {perm = [1, 0]} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %res : tensor<3x2xf32>
}
