// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: onnx-mlir-opt --convert-onnx-to-tosa="excluded-ops=Clip" --mlir-print-op-generic %s | FileCheck %s --check-prefix=ONNX --implicit-check-not='"tosa.clamp"'
// RUN: onnx-mlir-opt --convert-onnx-to-tosa --mlir-print-op-generic %s | FileCheck %s --check-prefix=TOSA --implicit-check-not='"onnx.Clip"'

// ONNX-LABEL: sym_name = "runtime_scale"
// ONNX-DAG: %[[MIN:[0-9]+]] = "tosa.const"() <{value = dense<-128> : tensor<i32>}>
// ONNX-DAG: %[[MAX:[0-9]+]] = "tosa.const"() <{value = dense<127> : tensor<i32>}>
// ONNX: %[[CLIPPED:[0-9]+]] = "onnx.Clip"({{%[0-9]+}}, %[[MIN]], %[[MAX]])
// ONNX: "tosa.cast"(%[[CLIPPED]])
// TOSA: "tosa.clamp"
func.func @runtime_scale(%x: tensor<1x4xf32>, %scale: tensor<f32>, %zero: tensor<i8>) -> tensor<1x4xi8> {
  %q = "onnx.QuantizeLinear"(%x, %scale, %zero) {axis = 1 : si64} : (tensor<1x4xf32>, tensor<f32>, tensor<i8>) -> tensor<1x4xi8>
  return %q : tensor<1x4xi8>
}
