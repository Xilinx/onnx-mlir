// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt %s --onnx-form-deferred-foldable-expressions | FileCheck %s

func.func @split_per_tensor() -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %w = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "w", offset = 0 : i64, path = "/not/read", scope = []} : () -> tensor<2x8xi8>
  %scale = onnx.Constant dense<0.125> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %sizes = onnx.Constant dense<4> : tensor<2xi64>
  %x = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["expressed"], axis = 1 : si64, onnx_node_name = "dq"} : (tensor<2x8xi8>, tensor<f32>, tensor<i8>) -> tensor<2x8xf32>
  %parts:2 = "onnx.Split"(%x, %sizes) {ResultNames = ["first", "second"], axis = 1 : si64, onnx_node_name = "split"} : (tensor<2x8xf32>, tensor<2xi64>) -> (tensor<2x4xf32>, tensor<2x4xf32>)
  return %parts#0, %parts#1 : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @split_per_tensor
// CHECK: %[[DEFERRED:[^ ]+]]:2 = "onnx.DeferredFoldable"
// CHECK: ^bb0(%[[DATA:[^:]+]]: tensor<2x8xi8>, %[[SCALE:[^:]+]]: tensor<f32>, %[[ZERO:[^:]+]]: tensor<i8>, %[[SIZES:[^:]+]]: tensor<2xi64>)
// CHECK: %[[PARTS:[^ ]+]]:2 = "onnx.Split"(%[[DATA]], %[[SIZES]]) {axis = 1 : si64}
// CHECK-SAME: -> (tensor<2x4xi8>, tensor<2x4xi8>)
// CHECK: %[[FIRST:[^ ]+]] = "onnx.DequantizeLinear"(%[[PARTS]]#0, %[[SCALE]], %[[ZERO]]) {ResultNames = ["first"], axis = 1 : si64, block_size = 0 : si64}
// CHECK: %[[SECOND:[^ ]+]] = "onnx.DequantizeLinear"(%[[PARTS]]#1, %[[SCALE]], %[[ZERO]]) {ResultNames = ["second"], axis = 1 : si64, block_size = 0 : si64}
// CHECK: onnx.Yield %[[FIRST]], %[[SECOND]]
// CHECK: }) {ResultNames = ["first", "second"], onnx_node_name = "split"}
// CHECK: return %[[DEFERRED]]#0, %[[DEFERRED]]#1

func.func @split_quantized_axis() -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %w = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "w", offset = 0 : i64, path = "/not/read", scope = []} : () -> tensor<2x8xi8>
  %scale = onnx.Constant dense<[0.125, 0.5, 0.25, 0.125, 0.5, 0.25, 0.125, 0.5]> : tensor<8xf32>
  %zero = onnx.Constant dense<0> : tensor<8xi8>
  %sizes = onnx.Constant dense<4> : tensor<2xi64>
  %x = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 1 : si64} : (tensor<2x8xi8>, tensor<8xf32>, tensor<8xi8>) -> tensor<2x8xf32>
  %parts:2 = "onnx.Split"(%x, %sizes) {axis = 1 : si64} : (tensor<2x8xf32>, tensor<2xi64>) -> (tensor<2x4xf32>, tensor<2x4xf32>)
  return %parts#0, %parts#1 : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @split_quantized_axis
// CHECK: %[[DQ:[^ ]+]] = "onnx.DequantizeLinear"{{.*}} -> tensor<2x8xf32>
// CHECK: %[[PARTS:[^ ]+]]:2 = "onnx.Split"(%[[DQ]], {{.*}} -> (tensor<2x4xf32>, tensor<2x4xf32>)
// CHECK: onnx.Yield %[[PARTS]]#0, %[[PARTS]]#1
