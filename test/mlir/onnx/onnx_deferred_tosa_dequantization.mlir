// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions %s | FileCheck %s

// Each layout operation uses the stored integer values. The final DQ keeps
// the original scale and zero point.
// CHECK-LABEL: func.func @layout_then_dequantize(
// CHECK-DAG: %[[W:[^ ]+]] = "onnx.InitializerSource"
// CHECK-DAG: %[[SCALE:[^ ]+]] = onnx.Constant dense<5.000000e-01> : tensor<f32>
// CHECK-DAG: %[[ZERO:[^ ]+]] = onnx.Constant dense<3> : tensor<i8>
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"(%[[W]], %[[SCALE]], %[[ZERO]]
// CHECK: ^bb0(%[[DATA:[^:]+]]: tensor<2xi8>,
// CHECK-SAME: %[[S:[^:]+]]: tensor<f32>, %[[Z:[^:]+]]: tensor<i8>
// CHECK: %[[RESHAPED:[^ ]+]] = tosa.reshape %[[DATA]] {new_shape = array<i64: 1, 2>} : (tensor<2xi8>) -> tensor<1x2xi8>
// CHECK: %[[TRANSPOSED:[^ ]+]] = tosa.transpose %[[RESHAPED]], {{.*}} -> tensor<2x1xi8>
// CHECK: %[[TILED:[^ ]+]] = tosa.tile %[[TRANSPOSED]], {{.*}} -> tensor<2x2xi8>
// CHECK: %[[SLICE:[^ ]+]] = tosa.slice %[[TILED]] {{.*}} -> tensor<1x2xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[SLICE]], %[[S]], %[[Z]])
// CHECK: onnx.Yield %[[DQ]] : tensor<1x2xf32>
// CHECK: return %[[RESULT]] : tensor<1x2xf32>
func.func @layout_then_dequantize() -> tensor<1x2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<3> : tensor<i8>
  %value = "onnx.DequantizeLinear"(%source, %scale, %zero) : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %permutation = arith.constant dense<[1, 0]> : tensor<2xi32>
  %repetitions = tosa.const_shape {value = dense<[1, 2]> : tensor<2xindex>} : () -> !tosa.shape<2>
  %reshaped = tosa.reshape %value {new_shape = array<i64: 1, 2>} : (tensor<2xf32>) -> tensor<1x2xf32>
  %transposed = tosa.transpose %reshaped, %permutation : (tensor<1x2xf32>, tensor<2xi32>) -> tensor<2x1xf32>
  %tiled = tosa.tile %transposed, %repetitions : (tensor<2x1xf32>, !tosa.shape<2>) -> tensor<2x2xf32>
  %result = tosa.slice %tiled {start = array<i64: 1, 0>, size = array<i64: 1, 2>} : (tensor<2x2xf32>) -> tensor<1x2xf32>
  return %result : tensor<1x2xf32>
}

// Adding a leading axis would require remapping the per-axis parameters.
// CHECK-LABEL: func.func @per_axis_dequantize_then_reshape(
// CHECK: %[[RESULT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK-SAME: axis = 0 : si64
// CHECK: %[[RESHAPED:[^ ]+]] = tosa.reshape %[[DQ]] {new_shape = array<i64: 1, 2>} : (tensor<2xf32>) -> tensor<1x2xf32>
// CHECK: onnx.Yield %[[RESHAPED]] : tensor<1x2xf32>
// CHECK: return %[[RESULT]] : tensor<1x2xf32>
func.func @per_axis_dequantize_then_reshape() -> tensor<1x2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weight", path = "unread.onnx", scope = []} : () -> tensor<2xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zero = onnx.Constant dense<3> : tensor<2xi8>
  %value = "onnx.DequantizeLinear"(%source, %scale, %zero) {axis = 0 : si64} : (tensor<2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2xf32>
  %result = tosa.reshape %value {new_shape = array<i64: 1, 2>} : (tensor<2xf32>) -> tensor<1x2xf32>
  return %result : tensor<1x2xf32>
}

// TOSA reshape cannot take this quantized element type. Keep it on the
// dequantized values even though its body is eligible for formation.
// CHECK-LABEL: func.func @storage_type_outside_tosa()
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK: %[[RESHAPE:[^ ]+]] = tosa.reshape %[[DQ]]
// CHECK: onnx.Yield %[[RESHAPE]]
func.func @storage_type_outside_tosa() -> tensor<2x2xf32> {
  %source = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<4xi8>
  %value = "onnx.DeferredFoldable"(%source) ({
  ^bb0(%arg: tensor<4xi8>):
    %i2 = tosa.cast %arg : (tensor<4xi8>) -> tensor<4xi2>
    %q = quant.scast %i2 : tensor<4xi2> to tensor<4x!quant.uniform<i2:f32, 5.000000e-01>>
    %s = onnx.Constant dense<0.5> : tensor<f32>
    %none = "onnx.NoValue"() : () -> none
    %dq = "onnx.DequantizeLinear"(%q, %s, %none) : (tensor<4x!quant.uniform<i2:f32, 5.000000e-01>>, tensor<f32>, none) -> tensor<4xf32>
    onnx.Yield %dq : tensor<4xf32>
  }) : (tensor<4xi8>) -> tensor<4xf32>
  %r = tosa.reshape %value {new_shape = array<i64: 2, 2>} : (tensor<4xf32>) -> tensor<2x2xf32>
  return %r : tensor<2x2xf32>
}
