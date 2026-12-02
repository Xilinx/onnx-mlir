// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --convert-onnx-to-tosa %s | FileCheck %s

// A named source and its independent MatMul result retain producer identities.
func.func @named_producer_fallback(%x: tensor<1x2x3xf32>) -> tensor<1x2x3xf32> {
  %w = onnx.Constant {ResultNames = ["w"]} dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>
  %y = "onnx.MatMul"(%w, %x) {ResultNames = ["y"]} : (tensor<1x2x2xf32>, tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  return %y : tensor<1x2x3xf32>
}
// CHECK-LABEL: @named_producer_fallback(
// CHECK-SAME: %[[X0:[^: ]+]]: tensor<1x2x3xf32>
// CHECK: %[[W:[a-zA-Z0-9_]+]] = "tosa.const"()
// CHECK-SAME{LITERAL}: ResultNames = ["w"]
// CHECK: %[[Y0:[A-Za-z0-9_]+]] = tosa.matmul %[[W]], %[[X0]]
// CHECK-SAME{LITERAL}: ResultNames = ["y"]
// CHECK: return %[[Y0]] : tensor<1x2x3xf32>

// Multiple aliases belong to the actual source value.
func.func @logical_override(%x: tensor<1x2x3xf32>) -> tensor<1x2x3xf32> {
  %w = onnx.Constant {ResultNames = [[["w"], ["logical_w"]]]} dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>
  %y = "onnx.MatMul"(%w, %x) {ResultNames = ["y"]} : (tensor<1x2x2xf32>, tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  return %y : tensor<1x2x3xf32>
}
// CHECK-LABEL: @logical_override(
// CHECK-SAME: %[[X1:[^: ]+]]: tensor<1x2x3xf32>
// CHECK: %[[W:[a-zA-Z0-9_]+]] = "tosa.const"()
// CHECK-SAME{LITERAL}: ResultNames = [[["w"], ["logical_w"]]]
// CHECK: %[[Y1:[A-Za-z0-9_]+]] = tosa.matmul %[[W]], %[[X1]]
// CHECK-SAME{LITERAL}: ResultNames = ["y"]
// CHECK: return %[[Y1]] : tensor<1x2x3xf32>

// A producer Unknown remains on that source without poisoning output y.
func.func @explicit_unknown(%x: tensor<1x2x3xf32>) -> tensor<1x2x3xf32> {
  %w = onnx.Constant {ResultNames = [[""]]} dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>
  %y = "onnx.MatMul"(%w, %x) {ResultNames = ["y"]} : (tensor<1x2x2xf32>, tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  return %y : tensor<1x2x3xf32>
}
// CHECK-LABEL: @explicit_unknown(
// CHECK-SAME: %[[X2:[^: ]+]]: tensor<1x2x3xf32>
// CHECK: %[[W:[a-zA-Z0-9_]+]] = "tosa.const"()
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[Y2:[A-Za-z0-9_]+]] = tosa.matmul %[[W]], %[[X2]]
// CHECK-SAME{LITERAL}: ResultNames = ["y"]
// CHECK: return %[[Y2]] : tensor<1x2x3xf32>

// An unnamed source must not borrow the independent MatMul output identity.
func.func @unnamed_source(%x: tensor<1x2x3xf32>) -> tensor<1x2x3xf32> {
  %w = onnx.Constant dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>
  %y = "onnx.MatMul"(%w, %x) {ResultNames = ["y"]} : (tensor<1x2x2xf32>, tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
  return %y : tensor<1x2x3xf32>
}
// CHECK-LABEL: @unnamed_source(
// CHECK-SAME: %[[X3:[^: ]+]]: tensor<1x2x3xf32>
// CHECK: %[[W:[a-zA-Z0-9_]+]] = "tosa.const"()
// CHECK-NOT: ResultNames
// CHECK: %[[Y3:[A-Za-z0-9_]+]] = tosa.matmul %[[W]], %[[X3]]
// CHECK-SAME{LITERAL}: ResultNames = ["y"]
// CHECK: return %[[Y3]] : tensor<1x2x3xf32>
