// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions="enable-qdq" %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-form-deferred-foldable-expressions %s | FileCheck %s --check-prefix=DISABLED

// CHECK-LABEL: func.func @per_tensor(
// CHECK: "onnx.DeferredFoldable"
// CHECK: %[[TILE:[^ ]+]] = "onnx.Tile"{{.*}} -> tensor<4xi8>
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"(%[[TILE]],
// CHECK: onnx.Yield %[[DQ]]
// DISABLED-LABEL: func.func @per_tensor(
// DISABLED: "onnx.DequantizeLinear"
// DISABLED: %[[TILE:[^ ]+]] = "onnx.Tile"
// DISABLED: onnx.Yield %[[TILE]]
func.func @per_tensor() -> tensor<4xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "/not/read.onnx", scope = []} : () -> tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<i8>
  %repeats = onnx.Constant dense<2> : tensor<1xi64>
  %dequantized = "onnx.DequantizeLinear"(%w, %scale, %zp) {axis = 0 : si64} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %out = "onnx.Tile"(%dequantized, %repeats) : (tensor<2xf32>, tensor<1xi64>) -> tensor<4xf32>
  return %out : tensor<4xf32>
}

// CHECK-LABEL: func.func @per_axis(
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"
// CHECK: %[[TILE:[^ ]+]] = "onnx.Tile"(%[[DQ]],
// CHECK: onnx.Yield %[[TILE]]
func.func @per_axis() -> tensor<4xf32> {
  %w = "onnx.InitializerSource"() {kind = "onnx_model", name = "weights", path = "/not/read.onnx", scope = []} : () -> tensor<2xi8>
  %scale = onnx.Constant dense<[0.5, 0.25]> : tensor<2xf32>
  %zp = onnx.Constant dense<0> : tensor<2xi8>
  %repeats = onnx.Constant dense<2> : tensor<1xi64>
  %dequantized = "onnx.DequantizeLinear"(%w, %scale, %zp) {axis = 0 : si64} : (tensor<2xi8>, tensor<2xf32>, tensor<2xi8>) -> tensor<2xf32>
  %out = "onnx.Tile"(%dequantized, %repeats) : (tensor<2xf32>, tensor<1xi64>) -> tensor<4xf32>
  return %out : tensor<4xf32>
}
