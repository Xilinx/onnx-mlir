// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt %s --onnx-form-deferred-foldable-expressions | FileCheck %s

func.func @split_per_tensor() -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %w = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "w", offset = 0 : i64, path = "/not/read", scope = []} : () -> tensor<2x8xi8>
  %scale = onnx.Constant dense<0.125> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %sizes = onnx.Constant dense<4> : tensor<2xi64>
  %x = "onnx.DequantizeLinear"(%w, %scale, %zero) {axis = 1 : si64} : (tensor<2x8xi8>, tensor<f32>, tensor<i8>) -> tensor<2x8xf32>
  %parts:2 = "onnx.Split"(%x, %sizes) {axis = 1 : si64} : (tensor<2x8xf32>, tensor<2xi64>) -> (tensor<2x4xf32>, tensor<2x4xf32>)
  return %parts#0, %parts#1 : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func.func @split_per_tensor
// CHECK: %[[DEFERRED:[^ ]+]]:2 = "onnx.DeferredFoldable"
// CHECK: %[[PARTS:[^ ]+]]:2 = "onnx.Split"{{.*}} -> (tensor<2x4xi8>, tensor<2x4xi8>)
// CHECK-DAG: %[[FIRST:[^ ]+]] = "onnx.DequantizeLinear"(%[[PARTS]]#0
// CHECK-DAG: %[[SECOND:[^ ]+]] = "onnx.DequantizeLinear"(%[[PARTS]]#1
// CHECK: onnx.Yield %[[FIRST]], %[[SECOND]]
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
