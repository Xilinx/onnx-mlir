// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

// TOSA cannot represent this quantized element type. Conversion must leave
// layout ops on the f32 result of dequantization.
func.func @grouped_conv_with_non_tosa_storage(%input: tensor<1x4x8x8xf32>) -> tensor<1x8x6x6xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "unread.onnx", scope = []} : () -> tensor<8x2x3x3xi8>
  %s = "onnx.InitializerSource"() {kind = "onnx_model", name = "scale", path = "unread.onnx", scope = []} : () -> tensor<f32>
  %weights = "onnx.DeferredFoldable"(%w, %s) ({
  ^bb0(%data: tensor<8x2x3x3xi8>, %scale: tensor<f32>):
    %codes = tosa.cast %data : (tensor<8x2x3x3xi8>) -> tensor<8x2x3x3xi2>
    %quantized = quant.scast %codes : tensor<8x2x3x3xi2> to tensor<8x2x3x3x!quant.uniform<i2:f32, 5.000000e-01>>
    %none = "onnx.NoValue"() : () -> none
    %dq = "onnx.DequantizeLinear"(%quantized, %scale, %none) : (tensor<8x2x3x3x!quant.uniform<i2:f32, 5.000000e-01>>, tensor<f32>, none) -> tensor<8x2x3x3xf32>
    onnx.Yield %dq : tensor<8x2x3x3xf32>
  }) : (tensor<8x2x3x3xi8>, tensor<f32>) -> tensor<8x2x3x3xf32>
  %bias = onnx.Constant dense<0.0> : tensor<8xf32>
  %out = "onnx.Conv"(%input, %weights, %bias) {auto_pad = "NOTSET", dilations = [1, 1], group = 2 : si64, kernel_shape = [3, 3], pads = [0, 0, 0, 0], strides = [1, 1]} : (tensor<1x4x8x8xf32>, tensor<8x2x3x3xf32>, tensor<8xf32>) -> tensor<1x8x6x6xf32>
  return %out : tensor<1x8x6x6xf32>
}

// CHECK-LABEL: func.func @grouped_conv_with_non_tosa_storage(
// CHECK: %[[WEIGHT:[^ ]+]] = "onnx.DeferredFoldable"
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK: %[[TRANSPOSE:[^ ]+]] = tosa.transpose %[[DQ]]
// CHECK: %[[SLICE:[^ ]+]] = tosa.slice %[[TRANSPOSE]]
// CHECK: onnx.Yield %[[SLICE]]
// CHECK: tosa.conv2d {{[^,]*}}, %[[WEIGHT]],
