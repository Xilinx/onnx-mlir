// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --decompose-onnx=enable-split-to-slice %s --split-input-file | FileCheck %s

// Two differently sized outputs have independent identities. The third has
// no direct name and uses the producer identity with its exact Slice range.
func.func @split_selected_input(%x: tensor<8xf32>) -> (tensor<3xf32>, tensor<1xf32>, tensor<4xf32>, tensor<8xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = ["producer"]} : (tensor<8xf32>) -> tensor<8xf32>
  %sizes = onnx.Constant dense<[1,4,3]> : tensor<3xi64>
  %s:3 = "onnx.Split"(%p, %sizes) {axis = 0 : si64, ResultNames = ["head", [["center"], ["middle"]]]} : (tensor<8xf32>, tensor<3xi64>) -> (tensor<1xf32>, tensor<4xf32>, tensor<3xf32>)
  return %s#2, %s#0, %s#1, %p : tensor<3xf32>, tensor<1xf32>, tensor<4xf32>, tensor<8xf32>
}
// CHECK-LABEL: func.func @split_selected_input
// CHECK: %[[P:[A-Za-z0-9_]+]] = "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = ["producer"]
// CHECK: %[[A:[A-Za-z0-9_]+]] = "onnx.Slice"(%[[P]],
// CHECK-SAME{LITERAL}: ResultNames = ["head"]
// CHECK: %[[B:[A-Za-z0-9_]+]] = "onnx.Slice"(%[[P]],
// CHECK-SAME{LITERAL}: ResultNames = [[["center"], ["middle"]]]
// CHECK: %[[C:[A-Za-z0-9_]+]] = "onnx.Slice"(%[[P]],
// CHECK-SAME{LITERAL}: ResultNames = [["producer", ["Slice", [8], [5], [8], [0], [3]]]]
// CHECK: return
// CHECK-SAME: %[[C]], %[[A]], %[[B]], %[[P]]

// -----

// Keep a pre-existing producer veto. A malformed result entry and an unnamed
// result derived from a producer conflict must both block inference.
func.func @blocked_input_and_results(%x: tensor<8xf32>) -> (tensor<2xf32>, tensor<6xf32>, tensor<8xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = [["producer", ["MultiUseConflict"]]]} : (tensor<8xf32>) -> tensor<8xf32>
  %sizes = onnx.Constant dense<[2,6]> : tensor<2xi64>
  %s:2 = "onnx.Split"(%p, %sizes) {axis = 0 : si64, ResultNames = [unit]} : (tensor<8xf32>, tensor<2xi64>) -> (tensor<2xf32>, tensor<6xf32>)
  return %s#0, %s#1, %p : tensor<2xf32>, tensor<6xf32>, tensor<8xf32>
}
// CHECK-LABEL: func.func @blocked_input_and_results
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = [["producer", ["MultiUseConflict"]]]
// CHECK: "onnx.Slice"
// CHECK-SAME{LITERAL}: ResultNames = [unit]
// CHECK: "onnx.Slice"
// CHECK-SAME{LITERAL}: ResultNames = [["producer", ["MultiUseConflict"], ["Slice", [8], [2], [8], [0], [6]]]]

// -----

// Unknown prevents choosing an alias; it does not erase the recorded aliases.
func.func @mixed_selected_input(%x: tensor<8xf32>) -> (tensor<6xf32>, tensor<2xf32>, tensor<8xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = [[[""], ["selected_a"], ["selected_b"]]]} : (tensor<8xf32>) -> tensor<8xf32>
  %sizes = onnx.Constant dense<[2,6]> : tensor<2xi64>
  %s:2 = "onnx.Split"(%p, %sizes) {axis = 0 : si64} : (tensor<8xf32>, tensor<2xi64>) -> (tensor<2xf32>, tensor<6xf32>)
  return %s#1, %s#0, %p : tensor<6xf32>, tensor<2xf32>, tensor<8xf32>
}
// CHECK-LABEL: func.func @mixed_selected_input
// CHECK: %[[P:[A-Za-z0-9_]+]] = "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["selected_a"], ["selected_b"]]]
// CHECK: %[[HEAD:[A-Za-z0-9_]+]] = "onnx.Slice"(%[[P]],
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["selected_a", ["Slice", [8], [0], [2], [0], [2]]], ["selected_b", ["Slice", [8], [0], [2], [0], [2]]]]]
// CHECK: %[[TAIL:[A-Za-z0-9_]+]] = "onnx.Slice"(%[[P]],
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["selected_a", ["Slice", [8], [2], [8], [0], [6]]], ["selected_b", ["Slice", [8], [2], [8], [0], [6]]]]]
// CHECK: return {{.*}}%[[TAIL]], %[[HEAD]], %[[P]]

// -----

// Invalid belongs to the corresponding result, not to every replacement.
func.func @nonleading_invalid_result(%x: tensor<8xf32>) -> (tensor<6xf32>, tensor<2xf32>) {
  %sizes = onnx.Constant dense<[2,6]> : tensor<2xi64>
  %s:2 = "onnx.Split"(%x, %sizes) {axis = 0 : si64, ResultNames = ["head", unit]} : (tensor<8xf32>, tensor<2xi64>) -> (tensor<2xf32>, tensor<6xf32>)
  return %s#1, %s#0 : tensor<6xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @nonleading_invalid_result
// CHECK: %[[HEAD:[A-Za-z0-9_]+]] = "onnx.Slice"
// CHECK-SAME{LITERAL}: ResultNames = ["head"]
// CHECK: %[[TAIL:[A-Za-z0-9_]+]] = "onnx.Slice"
// CHECK-SAME{LITERAL}: ResultNames = [unit]
// CHECK: return {{.*}}%[[TAIL]], %[[HEAD]]
