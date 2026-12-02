// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt %s --canonicalize-with-rn | FileCheck %s

// A named producer keeps its own complete identity even when a shared view
// feeds differently shaped branches and unrelated arithmetic.
// CHECK-LABEL: func.func @different_shared_views
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = ["source"]
// CHECK-NOT: MultiUseConflict
// CHECK-DAG: "onnx.Reshape"{{.*}}ResultNames = ["left"]
// CHECK-DAG: "onnx.Reshape"{{.*}}ResultNames = ["right"]
// CHECK-DAG: "onnx.Add"{{.*}}ResultNames = ["sum"]
// CHECK: return
func.func @different_shared_views(%x: tensor<1x6x4xf32>) -> (tensor<3x8xf32>, tensor<2x12xf32>, tensor<6x4xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = ["source"]} : (tensor<1x6x4xf32>) -> tensor<1x6x4xf32>
  %s0 = onnx.Constant dense<[6, 4]> : tensor<2xi64>
  %s1 = onnx.Constant dense<[3, 8]> : tensor<2xi64>
  %s2 = onnx.Constant dense<[2, 12]> : tensor<2xi64>
  %mid = "onnx.Reshape"(%p, %s0) : (tensor<1x6x4xf32>, tensor<2xi64>) -> tensor<6x4xf32>
  %left = "onnx.Reshape"(%mid, %s1) {ResultNames = ["left"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<3x8xf32>
  %right = "onnx.Reshape"(%mid, %s2) {ResultNames = ["right"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<2x12xf32>
  %sum = "onnx.Add"(%mid, %mid) {ResultNames = ["sum"]} : (tensor<6x4xf32>, tensor<6x4xf32>) -> tensor<6x4xf32>
  return %left, %right, %sum : tensor<3x8xf32>, tensor<2x12xf32>, tensor<6x4xf32>
}

// Keep the existing unresolved history; an independent known record is
// tested separately below.
// CHECK-LABEL: func.func @preexisting_conflict
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ["source", ["MultiUseConflict"]]
// CHECK: return
func.func @preexisting_conflict(%x: tensor<1x6x4xf32>) -> (tensor<3x8xf32>, tensor<2x12xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = [["source", ["MultiUseConflict"]]]} : (tensor<1x6x4xf32>) -> tensor<1x6x4xf32>
  %s0 = onnx.Constant dense<[6, 4]> : tensor<2xi64>
  %s1 = onnx.Constant dense<[3, 8]> : tensor<2xi64>
  %s2 = onnx.Constant dense<[2, 12]> : tensor<2xi64>
  %mid = "onnx.Reshape"(%p, %s0) : (tensor<1x6x4xf32>, tensor<2xi64>) -> tensor<6x4xf32>
  %left = "onnx.Reshape"(%mid, %s1) {ResultNames = ["left"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<3x8xf32>
  %right = "onnx.Reshape"(%mid, %s2) {ResultNames = ["right"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<2x12xf32>
  return %left, %right : tensor<3x8xf32>, tensor<2x12xf32>
}

// CHECK-LABEL: func.func @preexisting_unknown
// CHECK: "onnx.Relu"
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["right", ["Reshape", [2, 12], [1, 6, 4]]]]]
// CHECK: return
func.func @preexisting_unknown(%x: tensor<1x6x4xf32>) -> (tensor<3x8xf32>, tensor<2x12xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = [[""]]} : (tensor<1x6x4xf32>) -> tensor<1x6x4xf32>
  %s0 = onnx.Constant dense<[6, 4]> : tensor<2xi64>
  %s1 = onnx.Constant dense<[3, 8]> : tensor<2xi64>
  %s2 = onnx.Constant dense<[2, 12]> : tensor<2xi64>
  %mid = "onnx.Reshape"(%p, %s0) : (tensor<1x6x4xf32>, tensor<2xi64>) -> tensor<6x4xf32>
  %left = "onnx.Reshape"(%mid, %s1) {ResultNames = ["left"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<3x8xf32>
  %right = "onnx.Reshape"(%mid, %s2) {ResultNames = ["right"]} : (tensor<6x4xf32>, tensor<2xi64>) -> tensor<2x12xf32>
  return %left, %right : tensor<3x8xf32>, tensor<2x12xf32>
}

// Each branch restores the complete producer coordinate frame. The two
// outer reshapes restore the same value and share their input.
func.func @two_inverse_views(%x: tensor<1x6x1xf32>) -> (tensor<1x6x1xf32>, tensor<1x6x1xf32>) {
  %p = "onnx.Relu"(%x) {ResultNames = [["source", ["Reshape", [6], [1, 6, 1]]]]} : (tensor<1x6x1xf32>) -> tensor<1x6x1xf32>
  %s = onnx.Constant dense<[1, 6]> : tensor<2xi64>
  %t = onnx.Constant dense<[1, 6, 1]> : tensor<3xi64>
  %mid = "onnx.Reshape"(%p, %s) : (tensor<1x6x1xf32>, tensor<2xi64>) -> tensor<1x6xf32>
  %a = "onnx.Reshape"(%mid, %t) {ResultNames = ["branch_a"]} : (tensor<1x6xf32>, tensor<3xi64>) -> tensor<1x6x1xf32>
  %b = "onnx.Reshape"(%mid, %t) {ResultNames = ["branch_b"]} : (tensor<1x6xf32>, tensor<3xi64>) -> tensor<1x6x1xf32>
  return %a, %b : tensor<1x6x1xf32>, tensor<1x6x1xf32>
}
// CHECK-LABEL: func.func @two_inverse_views
// CHECK: %[[PRODUCER:[a-zA-Z0-9_]+]] = "onnx.Relu"
// CHECK-SAME: "source", ["Reshape", [6], [1, 6, 1]]
// CHECK-NOT: MultiUseConflict
// CHECK: return
// CHECK-SAME: %[[PRODUCER]], %[[PRODUCER]]
