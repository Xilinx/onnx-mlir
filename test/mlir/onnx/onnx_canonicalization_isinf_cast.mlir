// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates
// RUN: onnx-mlir-opt --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s

func.func @half_to_float(%x: tensor<2x3xf16>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = f32, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf32>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @half_to_float
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xf16>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.IsInf"([[X_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_0_]] : tensor<2x3xi1>
// CHECK:         }

// -----

func.func @bfloat_to_float(%x: tensor<2x3xbf16>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = f32, saturate = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xf32>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @bfloat_to_float
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xbf16>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.IsInf"([[X_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_0_]] : tensor<2x3xi1>
// CHECK:         }

// -----

func.func @float_to_double(%x: tensor<2x3xf32>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = f64, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf64>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @float_to_double
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xf32>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.IsInf"([[X_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_0_]] : tensor<2x3xi1>
// CHECK:         }

// -----

func.func @live_cast(%x: tensor<2x3xf16>) -> (tensor<2x3xi1>, tensor<2x3xf64>) {
  %cast = "onnx.Cast"(%x) {to = f64, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf64>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  return %inf, %cast : tensor<2x3xi1>, tensor<2x3xf64>
}

// CHECK-LABEL:  func.func @live_cast
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xf16>) -> (tensor<2x3xi1>, tensor<2x3xf64>) {
// CHECK-DAG:       [[VAR_0_:%.+]] = "onnx.Cast"([[X_]]) {saturate = 1 : si64, to = f64} : (tensor<2x3xf16>) -> tensor<2x3xf64>
// CHECK-DAG:       [[VAR_1_:%.+]] = "onnx.IsInf"([[X_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_1_]], [[VAR_0_]] : tensor<2x3xi1>, tensor<2x3xf64>
// CHECK:         }

// -----

func.func @narrow_exponent(%x: tensor<2x3xf32>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = f16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf16>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @narrow_exponent
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xf32>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Cast"([[X_]]) {saturate = 1 : si64, to = f16} : (tensor<2x3xf32>) -> tensor<2x3xf16>
// CHECK:           [[VAR_1_:%.+]] = "onnx.IsInf"([[VAR_0_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_1_]] : tensor<2x3xi1>
// CHECK:         }

// -----

func.func @narrow_precision(%x: tensor<2x3xf32>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = bf16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xbf16>
  %inf = "onnx.IsInf"(%cast) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @narrow_precision
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3xf32>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Cast"([[X_]]) {saturate = 1 : si64, to = bf16} : (tensor<2x3xf32>) -> tensor<2x3xbf16>
// CHECK:           [[VAR_1_:%.+]] = "onnx.IsInf"([[VAR_0_]]) {detect_negative = 0 : si64, detect_positive = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_1_]] : tensor<2x3xi1>
// CHECK:         }

// -----

func.func @quantized_source(%x: tensor<2x3x!quant.uniform<i8:f32, 0.5>>) -> tensor<2x3xi1> {
  %cast = "onnx.Cast"(%x) {to = f64, saturate = 1 : si64} : (tensor<2x3x!quant.uniform<i8:f32, 0.5>>) -> tensor<2x3xf64>
  %inf = "onnx.IsInf"(%cast) : (tensor<2x3xf64>) -> tensor<2x3xi1>
  return %inf : tensor<2x3xi1>
}

// CHECK-LABEL:  func.func @quantized_source
// CHECK-SAME:   ([[X_:%.+]]: tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01>>) -> tensor<2x3xi1> {
// CHECK:           [[VAR_0_:%.+]] = "onnx.Cast"([[X_]]) {saturate = 1 : si64, to = f64} : (tensor<2x3x!quant.uniform<i8:f32, 5.000000e-01>>) -> tensor<2x3xf64>
// CHECK:           [[VAR_1_:%.+]] = "onnx.IsInf"([[VAR_0_]]) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
// CHECK:           return [[VAR_1_]] : tensor<2x3xi1>
// CHECK:         }
