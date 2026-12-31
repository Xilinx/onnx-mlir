// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s
// RUN: onnx-mlir-opt --convert-onnx-to-tosa --trivial-dce %s -o %t
// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions %t | diff - %t

// CHECK-LABEL: func.func @conv_retained_weight
// CHECK: %[[SOURCE:[^ ]+]] = "onnx.InitializerSource"
// CHECK: %[[WEIGHT:[^ ]+]] = "onnx.DeferredFoldable"(%[[SOURCE]],
// CHECK: %[[TRANSPOSE:[^ ]+]] = tosa.transpose
// CHECK: onnx.Yield %[[TRANSPOSE]]
// CHECK: tosa.conv2d {{[^,]+}}, %[[WEIGHT]],
func.func @conv_retained_weight(%input: tensor<1x2x8x8xf32>) -> tensor<1x4x6x6xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "/not/read.onnx", scope = []} : () -> tensor<4x2x3x3xf32>
  %bias = onnx.Constant dense<0.0> : tensor<4xf32>
  %y = "onnx.Conv"(%input, %w, %bias) {auto_pad = "NOTSET", dilations = [1, 1], group = 1 : si64, kernel_shape = [3, 3], pads = [0, 0, 0, 0], strides = [1, 1]} : (tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>, tensor<4xf32>) -> tensor<1x4x6x6xf32>
  return %y : tensor<1x4x6x6xf32>
}
