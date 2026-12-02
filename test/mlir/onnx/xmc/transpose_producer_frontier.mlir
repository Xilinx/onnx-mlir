// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --onnx-transpose-optimization %s | FileCheck %s

// Opaque consumers keep the transpose intact, isolating producer fanout
// metadata from the separate numerical transpose-pushing rewrites.
func.func private @left(tensor<1x8x8x3xf32>)
func.func private @right(tensor<1x8x8x3xf32>)

// CHECK-LABEL: func.func @named_frontier
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = ["source"]
// CHECK-NOT: MultiUseConflict
// CHECK: %[[VIEW:[A-Za-z0-9_]+]] = "onnx.Transpose"
// CHECK-SAME{LITERAL}: ResultNames = [[["view"], ["source", ["Transpose", [1, 3, 8, 8], [0, 2, 3, 1], [1, 8, 8, 3]]]]]
// CHECK: call @left(%[[VIEW]])
// CHECK: call @right(%[[VIEW]])
// CHECK: return %[[VIEW]]
func.func @named_frontier(%x: tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32> {
  %p = "onnx.Relu"(%x) {ResultNames = ["source"]} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32>
  %t = "onnx.Transpose"(%p) {perm = [0, 2, 3, 1], ResultNames = [[["view"], ["source", ["Transpose", [1, 3, 8, 8], [0, 2, 3, 1], [1, 8, 8, 3]]]]]} : (tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32>
  "func.call"(%t) {callee = @left} : (tensor<1x8x8x3xf32>) -> ()
  "func.call"(%t) {callee = @right} : (tensor<1x8x8x3xf32>) -> ()
  return %t : tensor<1x8x8x3xf32>
}

// CHECK-LABEL: func.func @existing_conflict
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = [["source", ["MultiUseConflict"]]]
// CHECK: return
func.func @existing_conflict(%x: tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32> {
  %p = "onnx.Relu"(%x) {ResultNames = [["source", ["MultiUseConflict"]]]} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32>
  %t = "onnx.Transpose"(%p) {perm = [0, 2, 3, 1]} : (tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32>
  "func.call"(%t) {callee = @left} : (tensor<1x8x8x3xf32>) -> ()
  "func.call"(%t) {callee = @right} : (tensor<1x8x8x3xf32>) -> ()
  return %t : tensor<1x8x8x3xf32>
}

// CHECK-LABEL: func.func @existing_unknown
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: return
func.func @existing_unknown(%x: tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32> {
  %p = "onnx.Relu"(%x) {ResultNames = [[""]]} : (tensor<1x3x8x8xf32>) -> tensor<1x3x8x8xf32>
  %t = "onnx.Transpose"(%p) {perm = [0, 2, 3, 1]} : (tensor<1x3x8x8xf32>) -> tensor<1x8x8x3xf32>
  "func.call"(%t) {callee = @left} : (tensor<1x8x8x3xf32>) -> ()
  "func.call"(%t) {callee = @right} : (tensor<1x8x8x3xf32>) -> ()
  return %t : tensor<1x8x8x3xf32>
}
