// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s

func.func @swap_reshape(%a: tensor<1x2x3xf32>, %b: tensor<3x4xf32>) -> tensor<2x4xf32> {
  %shape = onnx.Constant dense<[2, 3]> : tensor<2xi64>
  %view = "onnx.Reshape"(%a, %shape) {allowzero = 0 : si64} : (tensor<1x2x3xf32>, tensor<2xi64>) -> tensor<2x3xf32>
  %mm = "onnx.MatMul"(%view, %b) : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %mm : tensor<2x4xf32>
}
// CHECK-LABEL: @swap_reshape
// CHECK: "onnx.MatMul"(%arg0, %arg1)
// CHECK: "onnx.Reshape"
// CHECK: return

func.func @fuse_add(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
  %mm = "onnx.MatMul"(%a, %b) : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%mm, %bias) {ResultNames = ["sum"]} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %sum : tensor<2x4xf32>
}
// CHECK-LABEL: @fuse_add
// CHECK-NOT: "onnx.MatMul"
// CHECK: "onnx.Gemm"(%arg0, %arg1, %arg2)
// CHECK-SAME{LITERAL}: ResultNames = ["sum"]
// CHECK-NOT: "onnx.Add"
// CHECK: return

func.func @gemm_add(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %mm = "onnx.Gemm"(%a, %b, %none) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 0 : si64} : (tensor<2x3xf32>, tensor<3x4xf32>, none) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%mm, %bias) {ResultNames = ["sum"]} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %sum : tensor<2x4xf32>
}
// CHECK-LABEL: @gemm_add
// CHECK: "onnx.Gemm"(%arg0, %arg1, %arg2)
// CHECK-SAME{LITERAL}: ResultNames = ["sum"]
// CHECK-NOT: "onnx.Add"
// CHECK: return

func.func @fuse_add_unknown(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>, %bias: tensor<4xf32>) -> tensor<2x4xf32> {
  %mm = "onnx.MatMul"(%a, %b) {ResultNames = ["pre_bias"]} : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%mm, %bias) {ResultNames = [[""]]} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
  return %sum : tensor<2x4xf32>
}
// CHECK-LABEL: @fuse_add_unknown
// CHECK-NOT: "onnx.MatMul"
// CHECK: "onnx.Gemm"(%arg0, %arg1, %arg2)
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-NOT: "onnx.Add"
// CHECK: return
