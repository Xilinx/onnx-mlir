// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt --canonicalize %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --canonicalize --shape-inference %s -split-input-file | FileCheck %s

// -----

// CHECK-LABEL: func.func @averagepool_upper(
func.func @averagepool_upper(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3], strides = [2, 2], count_include_pad = 1 : si64} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @averagepool_lower(
func.func @averagepool_lower(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3, 3], strides = [2, 2], count_include_pad = 1 : si64} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 1, 0, 1]
}

// -----

// CHECK-LABEL: func.func @averagepool_dilated(
func.func @averagepool_dilated(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], dilations = [2], count_include_pad = 1 : si64} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 2]
}

// -----

// CHECK-LABEL: func.func @averagepool_ceil_same(
func.func @averagepool_ceil_same(%x: tensor<1x2x5xf32>) -> tensor<1x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [2], strides = [2], ceil_mode = 1 : si64, count_include_pad = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x3xf32>
  onnx.Return %0 : tensor<1x2x3xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_small_kernel(
func.func @averagepool_small_kernel(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [1], strides = [3], count_include_pad = 1 : si64} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_valid(
func.func @averagepool_valid(%x: tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "VALID", kernel_shape = [3, 3], count_include_pad = 1 : si64} :
      (tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32>
  onnx.Return %0 : tensor<?x2x?x?xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0, 0, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_defaults(
func.func @averagepool_defaults(%x: tensor<?x2x?xf32>) -> tensor<?x2x?xf32> {
  %0 = "onnx.AveragePool"(%x) {kernel_shape = [3], count_include_pad = 1 : si64} :
      (tensor<?x2x?xf32>) -> tensor<?x2x?xf32>
  onnx.Return %0 : tensor<?x2x?xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_explicit(
func.func @averagepool_explicit(%x: tensor<1x2x5xf32>) -> tensor<1x2x4xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "NOTSET", kernel_shape = [3], strides = [2], pads = [2, 2], ceil_mode = 1 : si64, count_include_pad = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x4xf32>
  onnx.Return %0 : tensor<1x2x4xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 1 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [2, 2]
}

// -----

// CHECK-LABEL: func.func @averagepool_dynamic(
func.func @averagepool_dynamic(%x: tensor<1x2x?xf32>) -> tensor<1x2x?xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], count_include_pad = 1 : si64} :
      (tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  onnx.Return %0 : tensor<1x2x?xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "SAME_UPPER"
  // CHECK-SAME: count_include_pad = 1 : si64
}

// -----

// CHECK-LABEL: func.func @averagepool_dynamic_batch(
func.func @averagepool_dynamic_batch(%x: tensor<?x?x4xf32>) -> tensor<?x?x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3], strides = [2], count_include_pad = 1 : si64} :
      (tensor<?x?x4xf32>) -> tensor<?x?x2xf32>
  onnx.Return %0 : tensor<?x?x2xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_upper(
func.func @maxpoolsingleout_upper(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3], strides = [2, 2]} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_lower(
func.func @maxpoolsingleout_lower(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3, 3], strides = [2, 2]} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 1, 0, 1]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_dilated(
func.func @maxpoolsingleout_dilated(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], dilations = [2]} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 2]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_ceil_same(
func.func @maxpoolsingleout_ceil_same(%x: tensor<1x2x5xf32>) -> tensor<1x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [2], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x3xf32>
  onnx.Return %0 : tensor<1x2x3xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_small_kernel(
func.func @maxpoolsingleout_small_kernel(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [1], strides = [3]} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_valid(
func.func @maxpoolsingleout_valid(%x: tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "VALID", kernel_shape = [3, 3]} :
      (tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32>
  onnx.Return %0 : tensor<?x2x?x?xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0, 0, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_defaults(
func.func @maxpoolsingleout_defaults(%x: tensor<?x2x?xf32>) -> tensor<?x2x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {kernel_shape = [3]} :
      (tensor<?x2x?xf32>) -> tensor<?x2x?xf32>
  onnx.Return %0 : tensor<?x2x?xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_explicit(
func.func @maxpoolsingleout_explicit(%x: tensor<1x2x5xf32>) -> tensor<1x2x4xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "NOTSET", kernel_shape = [3], strides = [2], pads = [2, 2], ceil_mode = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x4xf32>
  onnx.Return %0 : tensor<1x2x4xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 1 : si64
  // CHECK-SAME: pads = [2, 2]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_dynamic(
func.func @maxpoolsingleout_dynamic(%x: tensor<1x2x?xf32>) -> tensor<1x2x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2]} :
      (tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  onnx.Return %0 : tensor<1x2x?xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "SAME_UPPER"
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_dynamic_batch(
func.func @maxpoolsingleout_dynamic_batch(%x: tensor<?x?x4xf32>) -> tensor<?x?x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3], strides = [2]} :
      (tensor<?x?x4xf32>) -> tensor<?x?x2xf32>
  onnx.Return %0 : tensor<?x?x2xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_valid_ceil(
func.func @averagepool_valid_ceil(%x: tensor<1x2x6xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "VALID", kernel_shape = [3], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x6xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @averagepool_same_3d(
func.func @averagepool_same_3d(%x: tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3, 3], strides = [2, 2, 2]} :
      (tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32>
  onnx.Return %0 : tensor<1x2x2x3x3xf32>
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_valid_ceil(
func.func @maxpoolsingleout_valid_ceil(%x: tensor<1x2x6xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "VALID", kernel_shape = [3], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x6xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @maxpoolsingleout_same_3d(
func.func @maxpoolsingleout_same_3d(%x: tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3, 3], strides = [2, 2, 2]} :
      (tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32>
  onnx.Return %0 : tensor<1x2x2x3x3xf32>
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "NOTSET"
  // CHECK-SAME: ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 0, 1, 1, 1]
}
