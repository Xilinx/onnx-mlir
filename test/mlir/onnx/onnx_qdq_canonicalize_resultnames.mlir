// (c) Copyright 2026 Advanced Micro Devices, Inc. All Rights reserved.

// RUN: onnx-mlir-opt --qdq-canonicalize %s -split-input-file | FileCheck %s

// Q1 -> DQ1 -> {Q2, Add}: folding DQ1 -> Q2 must keep Q1's name, because the
// Add still reads Q1's tensor. Q2's name must not overwrite it.
func.func @fold_qdq_dq_fanout_keeps_upstream_name(%arg0: tensor<1x8xf32>, %arg1: tensor<1x8xf32>) -> (tensor<1x8xi16>, tensor<1x8xf32>) {
  %0 = onnx.Constant dense<1.0e-04> : tensor<f32>
  %1 = onnx.Constant dense<0> : tensor<i16>
  %2 = "onnx.QuantizeLinear"(%arg0, %0, %1) {ResultNames = ["q1"], axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1x8xf32>, tensor<f32>, tensor<i16>) -> tensor<1x8xi16>
  %3 = "onnx.DequantizeLinear"(%2, %0, %1) {ResultNames = ["dq1"], axis = 1 : si64, block_size = 0 : si64} : (tensor<1x8xi16>, tensor<f32>, tensor<i16>) -> tensor<1x8xf32>
  %4 = "onnx.QuantizeLinear"(%3, %0, %1) {ResultNames = ["q2"], axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1x8xf32>, tensor<f32>, tensor<i16>) -> tensor<1x8xi16>
  %5 = "onnx.Add"(%3, %arg1) {ResultNames = ["add"]} : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xf32>
  return %4, %5 : tensor<1x8xi16>, tensor<1x8xf32>
}

// CHECK-LABEL: func.func @fold_qdq_dq_fanout_keeps_upstream_name
// CHECK:       %[[Q1:.*]] = "onnx.QuantizeLinear"
// CHECK-SAME:    ResultNames = {{\[\["q1", \["MultiUseConflict"\]\]\]}}
// CHECK:       %[[DQ1:.*]] = "onnx.DequantizeLinear"(%[[Q1]]
// CHECK-NOT:   onnx.QuantizeLinear
// CHECK:       %[[ADD:.*]] = "onnx.Add"(%[[DQ1]]
// CHECK:       return %[[Q1]], %[[ADD]]

// -----

// Q1 -> DQ1 -> Q2 with no other DQ1 consumer: Q2's name moves onto Q1, as
// before, because only Q2's tensor is still observable.
func.func @fold_qdq_single_use_takes_downstream_name(%arg0: tensor<1x8xf32>) -> tensor<1x8xi16> {
  %0 = onnx.Constant dense<1.0e-04> : tensor<f32>
  %1 = onnx.Constant dense<0> : tensor<i16>
  %2 = "onnx.QuantizeLinear"(%arg0, %0, %1) {ResultNames = ["q1"], axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1x8xf32>, tensor<f32>, tensor<i16>) -> tensor<1x8xi16>
  %3 = "onnx.DequantizeLinear"(%2, %0, %1) {ResultNames = ["dq1"], axis = 1 : si64, block_size = 0 : si64} : (tensor<1x8xi16>, tensor<f32>, tensor<i16>) -> tensor<1x8xf32>
  %4 = "onnx.QuantizeLinear"(%3, %0, %1) {ResultNames = ["q2"], axis = 1 : si64, block_size = 0 : si64, output_dtype = 0 : si64, saturate = 1 : si64} : (tensor<1x8xf32>, tensor<f32>, tensor<i16>) -> tensor<1x8xi16>
  return %4 : tensor<1x8xi16>
}

// CHECK-LABEL: func.func @fold_qdq_single_use_takes_downstream_name
// CHECK:       %[[Q1:.*]] = "onnx.QuantizeLinear"
// CHECK-SAME:    ResultNames = ["q2"]
// CHECK-NOT:   onnx.DequantizeLinear
// CHECK:       return %[[Q1]]
