// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --convert-onnx-to-tosa --mlir-print-op-generic %s | FileCheck %s

// Grouped Conv lowering slices the weights of each group. The per-tensor
// scale and zero point can stay deferred while the slice moves to i8.
func.func @grouped_conv_per_tensor(%input: tensor<1x4x8x8xf32>) -> tensor<1x8x6x6xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<8x2x3x3xi8>
  %s = "onnx.InitializerSource"() {kind = "onnx_model", name = "scale", path = "unread.onnx", scope = []} : () -> tensor<f32>
  %z = "onnx.InitializerSource"() {kind = "onnx_model", name = "zero", path = "unread.onnx", scope = []} : () -> tensor<i8>
  %weights = "onnx.DeferredFoldable"(%w, %s, %z) ({
  ^bb0(%data: tensor<8x2x3x3xi8>, %scale: tensor<f32>, %zero: tensor<i8>):
    %dq = "onnx.DequantizeLinear"(%data, %scale, %zero) : (tensor<8x2x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<8x2x3x3xf32>
    onnx.Yield %dq : tensor<8x2x3x3xf32>
  }) : (tensor<8x2x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<8x2x3x3xf32>
  %bias = onnx.Constant dense<0.0> : tensor<8xf32>
  %out = "onnx.Conv"(%input, %weights, %bias) {auto_pad = "NOTSET", dilations = [1, 1], group = 2 : si64, kernel_shape = [3, 3], pads = [0, 0, 0, 0], strides = [1, 1]} : (tensor<1x4x8x8xf32>, tensor<8x2x3x3xf32>, tensor<8xf32>) -> tensor<1x8x6x6xf32>
  return %out : tensor<1x8x6x6xf32>
}

// CHECK-LABEL: "func.func"()
// CHECK-SAME: sym_name = "grouped_conv_per_tensor"
// CHECK: "onnx.InitializerSource"() {{.*}}name = "scale"
// CHECK: "onnx.InitializerSource"() {{.*}}name = "zero"
// CHECK: %[[WEIGHTS:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: ^bb0({{.*}}%[[S:[^:]+]]: tensor<f32>, %[[Z:[^:]+]]: tensor<i8>
// CHECK: %[[SLICE:[^ ]+]] = "tosa.slice"
// CHECK-SAME: -> tensor<4x3x3x2xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[SLICE]], %[[S]], %[[Z]])
// CHECK: "onnx.Yield"(%[[DQ]])
// CHECK: "tosa.conv2d"({{[^,]*}}, %[[WEIGHTS]],

// A per-axis scale would also need to be sliced. Leave its DQ before Slice.
func.func @slice_per_axis() -> tensor<2xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<4xi8>
  %s = "onnx.InitializerSource"() {kind = "onnx_model", name = "per_axis_scale", path = "unread.onnx", scope = []} : () -> tensor<4xf32>
  %z = onnx.Constant dense<0> : tensor<4xi8>
  %weights = "onnx.DeferredFoldable"(%w, %s, %z) ({
  ^bb0(%data: tensor<4xi8>, %scale: tensor<4xf32>, %zero: tensor<4xi8>):
    %dq = "onnx.DequantizeLinear"(%data, %scale, %zero) {axis = 0 : si64} : (tensor<4xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<4xf32>
    onnx.Yield %dq : tensor<4xf32>
  }) : (tensor<4xi8>, tensor<4xf32>, tensor<4xi8>) -> tensor<4xf32>
  %start = onnx.Constant dense<1> : tensor<1xi64>
  %end = onnx.Constant dense<3> : tensor<1xi64>
  %axis = onnx.Constant dense<0> : tensor<1xi64>
  %step = onnx.Constant dense<1> : tensor<1xi64>
  %out = "onnx.Slice"(%weights, %start, %end, %axis, %step) : (tensor<4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}

// CHECK-LABEL: "func.func"()
// CHECK-SAME: sym_name = "slice_per_axis"
// CHECK: "onnx.DeferredFoldable"
// CHECK: %[[PER_AXIS:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK: %[[OUTPUT:[^ ]+]] = "tosa.slice"(%[[PER_AXIS]])
// CHECK-SAME: -> tensor<2xf32>
// CHECK: "onnx.Yield"(%[[OUTPUT]])
