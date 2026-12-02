// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt %s --constprop-onnx="enable-qdq" | FileCheck %s

// Removing DQ/Gather/Q uses the original integer source, while the final
// quantized output keeps its own independent identity.

// CHECK-LABEL: func.func @gather_source_alias(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[["weights"], ["weight_alias"]]]
// CHECK: "onnx.Gather"(%[[W]], %arg0)
// CHECK-SAME: ResultNames = ["selected_codes"]
// CHECK-SAME: -> tensor<1xi8>
// CHECK-NOT: "onnx.DequantizeLinear"
// CHECK-NOT: "onnx.QuantizeLinear"
func.func @gather_source_alias(%indices: tensor<1xi64> {onnx.name = "indices"}) -> tensor<1xi8> {
  %w = onnx.Constant {ResultNames = [[["weights"], ["weight_alias"]]]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %gather = "onnx.Gather"(%dq, %indices) {axis = 0 : si64, ResultNames = ["selected_floats"]} : (tensor<2xf32>, tensor<1xi64>) -> tensor<1xf32>
  %q = "onnx.QuantizeLinear"(%gather, %scale, %zero) {ResultNames = ["selected_codes"]} : (tensor<1xf32>, tensor<f32>, tensor<i8>) -> tensor<1xi8>
  return %q : tensor<1xi8>
}

// CHECK-LABEL: func.func @gather_no_override(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = ["weights"]
// CHECK: "onnx.Gather"(%[[W]], %arg0)
// CHECK-SAME: ResultNames = ["selected_codes"]
// CHECK-SAME: -> tensor<1xi8>
// CHECK-NOT: "onnx.DequantizeLinear"
// CHECK-NOT: "onnx.QuantizeLinear"
func.func @gather_no_override(%indices: tensor<1xi64> {onnx.name = "indices"}) -> tensor<1xi8> {
  %w = onnx.Constant {ResultNames = ["weights"]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %gather = "onnx.Gather"(%dq, %indices) {axis = 0 : si64, ResultNames = ["selected_floats"]} : (tensor<2xf32>, tensor<1xi64>) -> tensor<1xf32>
  %q = "onnx.QuantizeLinear"(%gather, %scale, %zero) {ResultNames = ["selected_codes"]} : (tensor<1xf32>, tensor<f32>, tensor<i8>) -> tensor<1xi8>
  return %q : tensor<1xi8>
}

// CHECK-LABEL: func.func @gather_unknown(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Gather"(%[[W]], %arg0)
// CHECK-SAME: ResultNames = ["selected_codes"]
// CHECK-SAME: -> tensor<1xi8>
// CHECK-NOT: "onnx.DequantizeLinear"
// CHECK-NOT: "onnx.QuantizeLinear"
func.func @gather_unknown(%indices: tensor<1xi64> {onnx.name = "indices"}) -> tensor<1xi8> {
  %w = onnx.Constant {ResultNames = [[""]]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %gather = "onnx.Gather"(%dq, %indices) {axis = 0 : si64, ResultNames = ["selected_floats"]} : (tensor<2xf32>, tensor<1xi64>) -> tensor<1xf32>
  %q = "onnx.QuantizeLinear"(%gather, %scale, %zero) {ResultNames = ["selected_codes"]} : (tensor<1xf32>, tensor<f32>, tensor<i8>) -> tensor<1xi8>
  return %q : tensor<1xi8>
}

// Moving Reshape before DQ keeps the integer source separate from the
// final floating output and retains the runtime shape operand.

// CHECK-LABEL: func.func @reshape_source_alias(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[["weights"], ["weight_alias"]]]
// CHECK: "onnx.Reshape"(%[[W]], %arg0)
// CHECK: "onnx.DequantizeLinear"
// CHECK-SAME: ResultNames = ["reshaped_floats"]
// CHECK: return
func.func @reshape_source_alias(%shape: tensor<2xi64> {onnx.name = "shape"}) -> tensor<1x2xf32> {
  %w = onnx.Constant {ResultNames = [[["weights"], ["weight_alias"]]]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %reshape = "onnx.Reshape"(%dq, %shape) {allowzero = 0 : si64, ResultNames = ["reshaped_floats"]} : (tensor<2xf32>, tensor<2xi64>) -> tensor<1x2xf32>
  return %reshape : tensor<1x2xf32>
}

// CHECK-LABEL: func.func @reshape_no_override(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = ["weights"]
// CHECK: "onnx.Reshape"(%[[W]], %arg0)
// CHECK: "onnx.DequantizeLinear"
// CHECK-SAME: ResultNames = ["reshaped_floats"]
// CHECK: return
func.func @reshape_no_override(%shape: tensor<2xi64> {onnx.name = "shape"}) -> tensor<1x2xf32> {
  %w = onnx.Constant {ResultNames = ["weights"]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %reshape = "onnx.Reshape"(%dq, %shape) {allowzero = 0 : si64, ResultNames = ["reshaped_floats"]} : (tensor<2xf32>, tensor<2xi64>) -> tensor<1x2xf32>
  return %reshape : tensor<1x2xf32>
}

// CHECK-LABEL: func.func @reshape_unknown(
// CHECK: %[[W:[A-Za-z0-9_]+]] = onnx.Constant
// CHECK-SAME{LITERAL}: ResultNames = [[""]]
// CHECK: "onnx.Reshape"(%[[W]], %arg0)
// CHECK: "onnx.DequantizeLinear"
// CHECK-SAME: ResultNames = ["reshaped_floats"]
// CHECK: return
func.func @reshape_unknown(%shape: tensor<2xi64> {onnx.name = "shape"}) -> tensor<1x2xf32> {
  %w = onnx.Constant {ResultNames = [[""]]} dense<[2, 4]> : tensor<2xi8>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zero = onnx.Constant dense<0> : tensor<i8>
  %dq = "onnx.DequantizeLinear"(%w, %scale, %zero) {ResultNames = ["floats"]} : (tensor<2xi8>, tensor<f32>, tensor<i8>) -> tensor<2xf32>
  %reshape = "onnx.Reshape"(%dq, %shape) {allowzero = 0 : si64, ResultNames = ["reshaped_floats"]} : (tensor<2xf32>, tensor<2xi64>) -> tensor<1x2xf32>
  return %reshape : tensor<1x2xf32>
}
