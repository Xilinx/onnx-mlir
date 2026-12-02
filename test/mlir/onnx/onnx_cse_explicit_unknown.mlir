// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --onnx-cse %s | FileCheck %s

func.func @known_before_explicit(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %a = "onnx.Abs"(%x) {ResultNames = ["A"]} : (tensor<2xf32>) -> tensor<2xf32>
  %u = "onnx.Abs"(%x) {ResultNames = [[""]]} : (tensor<2xf32>) -> tensor<2xf32>
  return %a, %u : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @known_before_explicit(
// CHECK: onnx.Abs
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["A"]]]
// CHECK-NOT: onnx.Abs
// CHECK: return

func.func @explicit_before_known(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %u = "onnx.Abs"(%x) {ResultNames = [[""]]} : (tensor<2xf32>) -> tensor<2xf32>
  %a = "onnx.Abs"(%x) {ResultNames = ["A"]} : (tensor<2xf32>) -> tensor<2xf32>
  return %u, %a : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @explicit_before_known(
// CHECK: onnx.Abs
// CHECK-SAME{LITERAL}: ResultNames = [[[""], ["A"]]]
// CHECK-NOT: onnx.Abs
// CHECK: return

func.func @legacy_before_known(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %u = "onnx.Abs"(%x) {ResultNames = [""]} : (tensor<2xf32>) -> tensor<2xf32>
  %a = "onnx.Abs"(%x) {ResultNames = ["A"]} : (tensor<2xf32>) -> tensor<2xf32>
  return %u, %a : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @legacy_before_known(
// CHECK: onnx.Abs
// CHECK-SAME{LITERAL}: ResultNames = ["A"]
// CHECK-NOT: onnx.Abs
// CHECK: return

func.func @explicit_before_legacy(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %u = "onnx.Abs"(%x) {ResultNames = [[""]]} : (tensor<2xf32>) -> tensor<2xf32>
  %v = "onnx.Abs"(%x) {ResultNames = [""]} : (tensor<2xf32>) -> tensor<2xf32>
  return %u, %v : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @explicit_before_legacy(
// CHECK: onnx.Abs
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-NOT: onnx.Abs
// CHECK: return

func.func @legacy_before_explicit(%x: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %v = "onnx.Abs"(%x) {ResultNames = [""]} : (tensor<2xf32>) -> tensor<2xf32>
  %u = "onnx.Abs"(%x) {ResultNames = [[""]]} : (tensor<2xf32>) -> tensor<2xf32>
  return %v, %u : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @legacy_before_explicit(
// CHECK: onnx.Abs
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK-NOT: onnx.Abs
// CHECK: return
