// RUN: onnx-mlir-opt --convert-to-channel-last --shape-inference %s -split-input-file | FileCheck %s
// -----

// CHECK-LABEL: func.func @channel_last_averagepool_upper(
func.func @channel_last_averagepool_upper(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3], strides = [2, 2], count_include_pad = 1 : si64} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_lower(
func.func @channel_last_averagepool_lower(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3, 3], strides = [2, 2], count_include_pad = 1 : si64} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 1, 0, 1]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_dilated(
func.func @channel_last_averagepool_dilated(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], dilations = [2], count_include_pad = 1 : si64} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 2]
  // CHECK-SAME: -> tensor<1x2x2xf32>
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_ceil_same(
func.func @channel_last_averagepool_ceil_same(%x: tensor<1x2x5xf32>) -> tensor<1x2x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [2], strides = [2], ceil_mode = 1 : si64, count_include_pad = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x3xf32>
  onnx.Return %0 : tensor<1x2x3xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_small_kernel(
func.func @channel_last_averagepool_small_kernel(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [1], strides = [3], count_include_pad = 1 : si64} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_valid(
func.func @channel_last_averagepool_valid(%x: tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "VALID", kernel_shape = [3, 3], count_include_pad = 1 : si64} :
      (tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32>
  onnx.Return %0 : tensor<?x2x?x?xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0, 0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_defaults(
func.func @channel_last_averagepool_defaults(%x: tensor<?x2x?xf32>) -> tensor<?x2x?xf32> {
  %0 = "onnx.AveragePool"(%x) {kernel_shape = [3], count_include_pad = 1 : si64} :
      (tensor<?x2x?xf32>) -> tensor<?x2x?xf32>
  onnx.Return %0 : tensor<?x2x?xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_explicit(
func.func @channel_last_averagepool_explicit(%x: tensor<1x2x5xf32>) -> tensor<1x2x4xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "NOTSET", kernel_shape = [3], strides = [2], pads = [2, 2], ceil_mode = 1 : si64, count_include_pad = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x4xf32>
  onnx.Return %0 : tensor<1x2x4xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 1 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [2, 2]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_dynamic(
func.func @channel_last_averagepool_dynamic(%x: tensor<1x2x?xf32>) -> tensor<1x2x?xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], count_include_pad = 1 : si64} :
      (tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  onnx.Return %0 : tensor<1x2x?xf32>
  // CHECK-NOT: "onnx.XFE
  // CHECK: "onnx.AveragePool"({{.*}}) {auto_pad = "SAME_UPPER"
  // CHECK-SAME: count_include_pad = 1 : si64
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_dynamic_batch(
func.func @channel_last_averagepool_dynamic_batch(%x: tensor<?x?x4xf32>) -> tensor<?x?x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3], strides = [2], count_include_pad = 1 : si64} :
      (tensor<?x?x4xf32>) -> tensor<?x?x2xf32>
  onnx.Return %0 : tensor<?x?x2xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: count_include_pad = 1 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_upper(
func.func @channel_last_maxpoolsingleout_upper(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3], strides = [2, 2]} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_lower(
func.func @channel_last_maxpoolsingleout_lower(%x: tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3, 3], strides = [2, 2]} :
      (tensor<1x2x4x5xf32>) -> tensor<1x2x2x3xf32>
  onnx.Return %0 : tensor<1x2x2x3xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 1, 0, 1]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_dilated(
func.func @channel_last_maxpoolsingleout_dilated(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2], dilations = [2]} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 2]
  // CHECK-SAME: -> tensor<1x2x2xf32>
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_ceil_same(
func.func @channel_last_maxpoolsingleout_ceil_same(%x: tensor<1x2x5xf32>) -> tensor<1x2x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [2], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x3xf32>
  onnx.Return %0 : tensor<1x2x3xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_small_kernel(
func.func @channel_last_maxpoolsingleout_small_kernel(%x: tensor<1x2x4xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [1], strides = [3]} :
      (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_valid(
func.func @channel_last_maxpoolsingleout_valid(%x: tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "VALID", kernel_shape = [3, 3]} :
      (tensor<?x2x?x?xf32>) -> tensor<?x2x?x?xf32>
  onnx.Return %0 : tensor<?x2x?x?xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0, 0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_defaults(
func.func @channel_last_maxpoolsingleout_defaults(%x: tensor<?x2x?xf32>) -> tensor<?x2x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {kernel_shape = [3]} :
      (tensor<?x2x?xf32>) -> tensor<?x2x?xf32>
  onnx.Return %0 : tensor<?x2x?xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_explicit(
func.func @channel_last_maxpoolsingleout_explicit(%x: tensor<1x2x5xf32>) -> tensor<1x2x4xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "NOTSET", kernel_shape = [3], strides = [2], pads = [2, 2], ceil_mode = 1 : si64} :
      (tensor<1x2x5xf32>) -> tensor<1x2x4xf32>
  onnx.Return %0 : tensor<1x2x4xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 1 : si64
  // CHECK-SAME: pads = [2, 2]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_dynamic(
func.func @channel_last_maxpoolsingleout_dynamic(%x: tensor<1x2x?xf32>) -> tensor<1x2x?xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3], strides = [2]} :
      (tensor<1x2x?xf32>) -> tensor<1x2x?xf32>
  onnx.Return %0 : tensor<1x2x?xf32>
  // CHECK-NOT: "onnx.XFE
  // CHECK: "onnx.MaxPoolSingleOut"({{.*}}) {auto_pad = "SAME_UPPER"
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_dynamic_batch(
func.func @channel_last_maxpoolsingleout_dynamic_batch(%x: tensor<?x?x4xf32>) -> tensor<?x?x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_LOWER", kernel_shape = [3], strides = [2]} :
      (tensor<?x?x4xf32>) -> tensor<?x?x2xf32>
  onnx.Return %0 : tensor<?x?x2xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [1, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_valid_ceil(
func.func @channel_last_averagepool_valid_ceil(%x: tensor<1x2x6xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "VALID", kernel_shape = [3], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x6xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_averagepool_same_3d(
func.func @channel_last_averagepool_same_3d(%x: tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32> {
  %0 = "onnx.AveragePool"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3, 3], strides = [2, 2, 2]} :
      (tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32>
  onnx.Return %0 : tensor<1x2x2x3x3xf32>
  // CHECK: "onnx.XFEAveragePool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 0, 1, 1, 1]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_valid_ceil(
func.func @channel_last_maxpoolsingleout_valid_ceil(%x: tensor<1x2x6xf32>) -> tensor<1x2x2xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "VALID", kernel_shape = [3], strides = [2], ceil_mode = 1 : si64} :
      (tensor<1x2x6xf32>) -> tensor<1x2x2xf32>
  onnx.Return %0 : tensor<1x2x2xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 0]
}

// -----

// CHECK-LABEL: func.func @channel_last_maxpoolsingleout_same_3d(
func.func @channel_last_maxpoolsingleout_same_3d(%x: tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32> {
  %0 = "onnx.MaxPoolSingleOut"(%x) {auto_pad = "SAME_UPPER", kernel_shape = [3, 3, 3], strides = [2, 2, 2]} :
      (tensor<1x2x4x5x6xf32>) -> tensor<1x2x2x3x3xf32>
  onnx.Return %0 : tensor<1x2x2x3x3xf32>
  // CHECK: "onnx.XFEMaxPool"({{.*}}) {ceil_mode = 0 : si64
  // CHECK-SAME: pads = [0, 1, 0, 1, 1, 1]
}
