// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --canonicalize-with-rn %s | FileCheck %s

// CHECK-LABEL: func.func @commute(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]:
// CHECK: %[[C:[a-zA-Z0-9_]+]] = onnx.Constant
// CHECK: "onnx.Min"(%[[X]], %[[C]])
// CHECK-SAME{LITERAL}: ResultNames = ["result"]
func.func @commute(%x: tensor<1xf32>) -> tensor<1xf32> {
  %c = onnx.Constant dense<4.0> : tensor<1xf32>
  %m = "onnx.Min"(%c, %x) {ResultNames = ["result"]} : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
  return %m : tensor<1xf32>
}

// CHECK-LABEL: func.func @commute_tosa(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]:
// CHECK: %[[C:[a-zA-Z0-9_]+]] = "tosa.const"
// CHECK: tosa.add %[[X]], %[[C]]
// CHECK-SAME{LITERAL}: ResultNames = ["result"]
func.func @commute_tosa(%x: tensor<1xf32>) -> tensor<1xf32> {
  %c = "tosa.const"() {value = dense<4.0> : tensor<1xf32>} : () -> tensor<1xf32>
  %m = "tosa.add"(%c, %x) {ResultNames = ["result"]} : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
  return %m : tensor<1xf32>
}

// CHECK-LABEL: func.func @rauw(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]:
// CHECK: "onnx.MatMul"(%[[X]], %arg1)
// CHECK-SAME{LITERAL}: ResultNames = ["result"]
func.func @rauw(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %identity = "onnx.Identity"(%x) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %m = "onnx.MatMul"(%identity, %w) {ResultNames = ["result"]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %m : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @repeated(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]:
// CHECK: %[[C:[a-zA-Z0-9_]+]] = onnx.Constant
// CHECK: "onnx.Min"(%[[X]], %[[X]], %[[C]])
// CHECK-SAME{LITERAL}: ResultNames = ["result"]
func.func @repeated(%x: tensor<1xf32>) -> tensor<1xf32> {
  %c = onnx.Constant dense<4.0> : tensor<1xf32>
  %m = "onnx.Min"(%c, %x, %x) {ResultNames = ["result"]} : (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
  return %m : tensor<1xf32>
}

// CHECK-LABEL: func.func @relocated_input(
// CHECK: "onnx.Relu"(%arg0)
// CHECK: "onnx.DepthToSpace"
func.func @relocated_input(%x: tensor<1x12x4x5xf32>) -> tensor<1x3x8x10xf32> {
  %layout = "onnx.DepthToSpace"(%x) {blocksize = 2 : si64, mode = "DCR"} : (tensor<1x12x4x5xf32>) -> tensor<1x3x8x10xf32>
  %m = "onnx.Relu"(%layout) : (tensor<1x3x8x10xf32>) -> tensor<1x3x8x10xf32>
  return %m : tensor<1x3x8x10xf32>
}

// Commutation changes operand order, not the result's explicit Unknown.
// CHECK-LABEL: func.func @unknown_result(
// CHECK: %[[C:[A-Za-z0-9_]+]] = onnx.Constant {ResultNames = ["constant"]}
// CHECK: "onnx.Min"(%arg0, %[[C]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
func.func @unknown_result(%x: tensor<1xf32>) -> tensor<1xf32> {
  %c = onnx.Constant {ResultNames = ["constant"]} dense<4.0> : tensor<1xf32>
  %m = "onnx.Min"(%c, %x) {ResultNames = [[""]]} : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
  return %m : tensor<1xf32>
}
