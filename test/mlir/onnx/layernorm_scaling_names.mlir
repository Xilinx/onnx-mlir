// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s
// CHECK-LABEL: @add_after_reshaped_norm
// CHECK: "onnx.LayerNormalization"{{.*}}ResultNames = {{\[\[}}""], "mean", "inv_stddev"]
// CHECK: "onnx.Reshape"{{.*}}ResultNames = ["biased"]
func.func @add_after_reshaped_norm(%x: tensor<1x3x2xf32>, %scale: tensor<2xf32>, %bias: tensor<2xf32>) -> tensor<3x2xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %y, %mean, %inv = "onnx.LayerNormalization"(%x,%scale,%none) {ResultNames=["before","mean","inv_stddev"],axis=2:si64,epsilon=1.0:f32,stash_type=1:si64} : (tensor<1x3x2xf32>,tensor<2xf32>,none) -> (tensor<1x3x2xf32>,tensor<1x3x1xf32>,tensor<1x3x1xf32>)
  %shape = onnx.Constant dense<[3,2]> : tensor<2xi64>
  %v = "onnx.Reshape"(%y,%shape) {ResultNames=["before_view"]} : (tensor<1x3x2xf32>,tensor<2xi64>) -> tensor<3x2xf32>
  %out = "onnx.Add"(%bias,%v) {ResultNames=["biased"]} : (tensor<2xf32>,tensor<3x2xf32>) -> tensor<3x2xf32>
  return %out : tensor<3x2xf32>
}

// CHECK-LABEL: @unit_scale
// CHECK: "onnx.LayerNormalization"{{.*}}ResultNames = ["before", "mean", "inv"]
func.func @unit_scale(%x: tensor<1x3x2xf32>) -> tensor<1x3x2xf32> {
  %scale = onnx.Constant dense<1.0> : tensor<2xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %y,%m,%i = "onnx.LayerNormalization"(%x,%scale,%none) {ResultNames=["before","mean","inv"], axis=2:si64,epsilon=1.0:f32,stash_type=1:si64} : (tensor<1x3x2xf32>,tensor<2xf32>,none) -> (tensor<1x3x2xf32>,tensor<1x3x1xf32>,tensor<1x3x1xf32>)
  %out = "onnx.Mul"(%y,%scale) {ResultNames=["after"]} : (tensor<1x3x2xf32>,tensor<2xf32>) -> tensor<1x3x2xf32>
  return %out : tensor<1x3x2xf32>
}

// CHECK-LABEL: @zero_bias
// CHECK: "onnx.LayerNormalization"{{.*}}ResultNames = ["before", "mean", "inv"]
func.func @zero_bias(%x: tensor<1x3x2xf32>, %scale: tensor<2xf32>) -> tensor<1x3x2xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<2xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %y,%m,%i = "onnx.LayerNormalization"(%x,%scale,%none) {ResultNames=["before","mean","inv"],axis=2:si64,epsilon=1.0:f32,stash_type=1:si64} : (tensor<1x3x2xf32>,tensor<2xf32>,none) -> (tensor<1x3x2xf32>,tensor<1x3x1xf32>,tensor<1x3x1xf32>)
  %out = "onnx.Add"(%y,%zero) {ResultNames=["after"]} : (tensor<1x3x2xf32>,tensor<2xf32>) -> tensor<1x3x2xf32>
  return %out : tensor<1x3x2xf32>
}
