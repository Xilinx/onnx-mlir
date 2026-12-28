// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

func.func @conv(%input: tensor<1x2x4x4xf32>, %weights: tensor<3x2x3x3xf32>, %bias: tensor<3xf32>) -> tensor<1x3x2x2xf32> {
  %out = "onnx.Conv"(%input, %weights, %bias) {ResultNames = ["conv"]} : (tensor<1x2x4x4xf32>, tensor<3x2x3x3xf32>, tensor<3xf32>) -> tensor<1x3x2x2xf32>
  return %out : tensor<1x3x2x2xf32>
}
// CHECK-LABEL: func.func @conv
// CHECK-NOT: ResultNames
// CHECK: %[[CONV:.*]] = tosa.transpose {{.*}}ResultNames = ["conv"]
// CHECK-NEXT: return %[[CONV]]

func.func @gemm(%a: tensor<3x5xf32>, %b: tensor<5x4xf32>, %bias: tensor<3x4xf32>) -> tensor<3x4xf32> {
  %out = "onnx.Gemm"(%a, %b, %bias) {ResultNames = ["gemm"]} : (tensor<3x5xf32>, tensor<5x4xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
  return %out : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @gemm
// CHECK-NOT: ResultNames
// CHECK: %[[GEMM:.*]] = tosa.reshape {{.*}}ResultNames = ["gemm"]
// CHECK-NEXT: return %[[GEMM]]

func.func @elementwise(%input: tensor<2xf32>) -> tensor<2xf32> {
  %bias = onnx.Constant {ResultNames = ["bias"]} dense<[1.0, 2.0]> : tensor<2xf32>
  %sum = "onnx.Add"(%input, %bias) {ResultNames = ["sum"]} : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %out = "onnx.Relu"(%sum) {ResultNames = ["activated"]} : (tensor<2xf32>) -> tensor<2xf32>
  return %out : tensor<2xf32>
}
// CHECK-LABEL: func.func @elementwise
// CHECK: %[[BIAS:.*]] = "tosa.const"() {{.*}}ResultNames = ["bias"]
// CHECK: %[[SUM:.*]] = tosa.add %{{.*}}, %[[BIAS]] {{.*}}ResultNames = ["sum"]
// CHECK: %[[ACT:.*]] = tosa.clamp %[[SUM]] {{.*}}ResultNames = ["activated"]
// CHECK-NEXT: return %[[ACT]]

func.func @split(%input: tensor<4x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %none = "onnx.NoValue"() {value} : () -> none
  %left, %right = "onnx.Split"(%input, %none) {ResultNames = ["left", "right"], axis = 0 : si64} : (tensor<4x3xf32>, none) -> (tensor<2x3xf32>, tensor<2x3xf32>)
  return %left, %right : tensor<2x3xf32>, tensor<2x3xf32>
}
// CHECK-LABEL: func.func @split
// CHECK-DAG: %[[LEFT:.*]] = tosa.slice {{.*}}ResultNames = ["left"]{{.*}}start = array<i64: 0, 0>
// CHECK-DAG: %[[RIGHT:.*]] = tosa.slice {{.*}}ResultNames = ["right"]{{.*}}start = array<i64: 2, 0>
// CHECK: return %[[LEFT]], %[[RIGHT]]
