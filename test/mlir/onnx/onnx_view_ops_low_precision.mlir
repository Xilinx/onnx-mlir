// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s

// These view ops can carry the same data element types as Transpose.
func.func @float8_view_ops(%data: tensor<2xf8E4M3FN>) -> tensor<2xf8E4M3FN> {
  %zero = onnx.Constant dense<0> : tensor<1xi64>
  %one = onnx.Constant dense<1> : tensor<1xi64>
  %two = onnx.Constant dense<2> : tensor<1xi64>
  %sizes = onnx.Constant dense<1> : tensor<2xi64>
  %slice = "onnx.Slice"(%data, %zero, %one, %zero, %one) : (tensor<2xf8E4M3FN>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1xf8E4M3FN>
  %expanded = "onnx.Expand"(%slice, %two) : (tensor<1xf8E4M3FN>, tensor<1xi64>) -> tensor<2xf8E4M3FN>
  %gathered = "onnx.Gather"(%expanded, %zero) {axis = 0 : si64} : (tensor<2xf8E4M3FN>, tensor<1xi64>) -> tensor<1xf8E4M3FN>
  %concat = "onnx.Concat"(%gathered, %gathered) {axis = 0 : si64} : (tensor<1xf8E4M3FN>, tensor<1xf8E4M3FN>) -> tensor<2xf8E4M3FN>
  %split:2 = "onnx.Split"(%concat, %sizes) {axis = 0 : si64} : (tensor<2xf8E4M3FN>, tensor<2xi64>) -> (tensor<1xf8E4M3FN>, tensor<1xf8E4M3FN>)
  %tile = "onnx.Tile"(%split#0, %two) : (tensor<1xf8E4M3FN>, tensor<1xi64>) -> tensor<2xf8E4M3FN>
  return %tile : tensor<2xf8E4M3FN>
}

func.func @gather_elements_float8(%data: tensor<2xf8E4M3FN>, %indices: tensor<1xi32>) -> tensor<1xf8E4M3FN> {
  %gathered = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<2xf8E4M3FN>, tensor<1xi32>) -> tensor<1xf8E4M3FN>
  return %gathered : tensor<1xf8E4M3FN>
}
// CHECK-LABEL: func.func @gather_elements_float8(
// CHECK: %[[OUT:[^ ]+]] = "onnx.GatherElements"
// CHECK-SAME: -> tensor<1xf8E4M3FN>
// CHECK: return %[[OUT]]

func.func @fold_narrow_tiles() -> (tensor<4xi4>, tensor<4xf8E4M3FN>) {
  %i4 = onnx.Constant dense<[1, -2]> : tensor<2xi4>
  %f8 = onnx.Constant dense<[1.0, 2.0]> : tensor<2xf8E4M3FN>
  %two = onnx.Constant dense<2> : tensor<1xi64>
  %itile = "onnx.Tile"(%i4, %two) : (tensor<2xi4>, tensor<1xi64>) -> tensor<4xi4>
  %ftile = "onnx.Tile"(%f8, %two) : (tensor<2xf8E4M3FN>, tensor<1xi64>) -> tensor<4xf8E4M3FN>
  return %itile, %ftile : tensor<4xi4>, tensor<4xf8E4M3FN>
}
// CHECK-LABEL: func.func @fold_narrow_tiles(
// CHECK-DAG: %[[INT:[^ ]+]] = onnx.Constant dense<[1, -2, 1, -2]> : tensor<4xi4>
// CHECK-DAG: %[[FLOAT:[^ ]+]] = onnx.Constant dense<[1.000000e+00, 2.000000e+00, 1.000000e+00, 2.000000e+00]> : tensor<4xf8E4M3FN>
// CHECK: return %[[INT]], %[[FLOAT]]
