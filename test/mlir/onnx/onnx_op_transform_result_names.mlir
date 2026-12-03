// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// RUN: onnx-mlir-opt --onnx-op-transform %s | FileCheck %s

func.func @matmul_add(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
  %product = "onnx.MatMul"(%a, %b) {ResultNames = ["product"]} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%product, %bias) {ResultNames = ["sum"]} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %sum : tensor<2x4xf32>
}
func.func @gemm_add(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %product = "onnx.Gemm"(%a, %b, %none) {ResultNames = ["product"]} : (tensor<2x3xf32>, tensor<3x4xf32>, none) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%product, %bias) {ResultNames = ["sum"]} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %sum : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @matmul_add
// CHECK: %[[MATMUL:.+]] = "onnx.Gemm"{{.*}}ResultNames = ["sum"]
// CHECK-NEXT: return %[[MATMUL]]
// CHECK-LABEL: func.func @gemm_add
// CHECK: %[[GEMM:.+]] = "onnx.Gemm"{{.*}}ResultNames = ["sum"]
// CHECK-NEXT: return %[[GEMM]]
