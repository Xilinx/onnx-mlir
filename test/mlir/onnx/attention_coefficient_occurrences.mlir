// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s

// Scaling reuses the original coefficient values without changing their
// independent identities. Changed coefficients must not borrow those names.

func.func @selected_aliases(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @selected_aliases(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @unknown(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @unknown(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @scalar_unknown(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @scalar_unknown(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @malformed(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @malformed(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @invalid_entry(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @invalid_entry(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @unit_inherits(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @unit_inherits(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @absent_inherits(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @absent_inherits(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @unit_scale_aliases(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = [[["S"], ["S_alias"]]], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @unit_scale_aliases(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = {{\[\[\["S"\], \["S_alias"\]\]\]}}}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = ["W"]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[["S"], ["S_alias"]]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = ["key"]

func.func @unit_scale_unknown(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = [[""]], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @unit_scale_unknown(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = {{\[\[""\]\]}}}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = ["W"]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = ["key"]

func.func @selected_aliases_div(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Div"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @selected_aliases_div(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Div"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Div"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @factor_aliases(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @factor_aliases(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @factor_unknown(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @factor_unknown(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]

func.func @factor_malformed(%lhs: tensor<1x1x3xf32>, %x: tensor<1x3x2xf32>) -> (tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>) {
  %w = "onnx.Constant"() {ResultNames = ["W"], value = dense<2.0> : tensor<2x2xf32>} : () -> tensor<2x2xf32>
  %b = "onnx.Constant"() {ResultNames = ["P"], value = dense<3.0> : tensor<2xf32>} : () -> tensor<2xf32>
  %p = "onnx.MatMul"(%x, %w) {ResultNames = ["projection"]} : (tensor<1x3x2xf32>, tensor<2x2xf32>) -> tensor<1x3x2xf32>
  %k = "onnx.Add"(%p, %b) {ResultNames = ["key"]} : (tensor<1x3x2xf32>, tensor<2xf32>) -> tensor<1x3x2xf32>
  %raw = "onnx.MatMul"(%lhs, %k) {ResultNames = ["product"]} : (tensor<1x1x3xf32>, tensor<1x3x2xf32>) -> tensor<1x1x2xf32>
  %factor = "onnx.Constant"() {ResultNames = ["F"], value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
  %out = "onnx.Mul"(%raw, %factor) {ResultNames = ["scaled"]} : (tensor<1x1x2xf32>, tensor<f32>) -> tensor<1x1x2xf32>
  return %out, %b, %factor : tensor<1x1x2xf32>, tensor<2xf32>, tensor<f32>
}
// CHECK-LABEL: func.func @factor_malformed(
// CHECK-DAG: %[[WEIGHT:.*]] = onnx.Constant {ResultNames = ["W"]}
// CHECK-DAG: %[[BIAS:.*]] = onnx.Constant {ResultNames = ["P"]}
// CHECK-DAG: %[[FACTOR:.*]] = onnx.Constant {ResultNames = ["F"]}
// CHECK: %[[SCALED_W:.*]] = "onnx.Mul"(%[[WEIGHT]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: %[[SCALED_B:.*]] = "onnx.Mul"(%[[BIAS]], %[[FACTOR]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Add"({{.*}}, %[[SCALED_B]])
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
