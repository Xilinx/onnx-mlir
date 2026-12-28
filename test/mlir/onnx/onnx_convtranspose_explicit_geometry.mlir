// RUN: onnx-mlir-opt --convert-to-channel-last --shape-inference %s -split-input-file | FileCheck %s --implicit-check-not=auto_pad --implicit-check-not='"onnx.ConvTranspose"'

// Automatic padding is resolved before creating the channel-last operation.

func.func @same_upper(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_UPPER", strides = [2, 2], output_padding = [1, 1]} : (tensor<1x4x3x5xf32>, tensor<4x6x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @same_upper(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [4, 4]
// CHECK-SAME: output_padding = [1, 1]
// CHECK-SAME: pads = [1, 1, 2, 2]
// CHECK-SAME: strides = [2, 2]
// CHECK-SAME: -> tensor<1x6x10x6xf32>

// -----

func.func @same_lower(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_LOWER", strides = [2, 2], output_padding = [1, 1]} : (tensor<1x4x3x5xf32>, tensor<4x6x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @same_lower(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [4, 4]
// CHECK-SAME: output_padding = [1, 1]
// CHECK-SAME: pads = [2, 2, 1, 1]
// CHECK-SAME: strides = [2, 2]
// CHECK-SAME: -> tensor<1x6x10x6xf32>

// -----

func.func @output_shape(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {output_shape = [6, 10], strides = [2, 2], output_padding = [1, 1]} : (tensor<1x4x3x5xf32>, tensor<4x6x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @output_shape(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [4, 4]
// CHECK-SAME: output_padding = [1, 1]
// CHECK-SAME: pads = [2, 2, 1, 1]
// CHECK-SAME: strides = [2, 2]
// CHECK-SAME: -> tensor<1x6x10x6xf32>

// -----

func.func @output_shape_upper(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_UPPER", output_shape = [6, 10], strides = [2, 2], output_padding = [1, 1]} : (tensor<1x4x3x5xf32>, tensor<4x6x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @output_shape_upper(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [4, 4]
// CHECK-SAME: output_padding = [1, 1]
// CHECK-SAME: pads = [1, 1, 2, 2]
// CHECK-SAME: strides = [2, 2]
// CHECK-SAME: -> tensor<1x6x10x6xf32>

// -----

func.func @valid(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x3x3xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "VALID", strides = [2, 2], output_padding = [1, 1]} : (tensor<1x4x3x5xf32>, tensor<4x6x3x3xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @valid(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [3, 3]
// CHECK-SAME: output_padding = [1, 1]
// CHECK-SAME: pads = [0, 0, 0, 0]
// CHECK-SAME: strides = [2, 2]
// CHECK-SAME: -> tensor<1x8x12x6xf32>

// -----

func.func @defaults(%x: tensor<2x4x3x5xf32>, %w: tensor<4x3x2x2xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {group = 2 : si64} : (tensor<2x4x3x5xf32>, tensor<4x3x2x2xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @defaults(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [2, 2]
// CHECK-SAME: output_padding = [0, 0]
// CHECK-SAME: pads = [0, 0, 0, 0]
// CHECK-SAME: strides = [1, 1]
// CHECK-SAME: -> tensor<2x4x6x6xf32>

// -----

func.func @asymmetric_dilation(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x3x3xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {dilations = [2, 1], strides = [1, 2], pads = [0, 1, 2, 0]} : (tensor<1x4x3x5xf32>, tensor<4x6x3x3xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @asymmetric_dilation(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [2, 1]
// CHECK-SAME: kernel_shape = [3, 3]
// CHECK-SAME: output_padding = [0, 0]
// CHECK-SAME: pads = [0, 1, 2, 0]
// CHECK-SAME: strides = [1, 2]
// CHECK-SAME: -> tensor<1x5x10x6xf32>

// -----

func.func @same_lower_1d(%x: tensor<2x4x3xf32>, %w: tensor<4x6x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_LOWER", strides = [2], output_padding = [1]} : (tensor<2x4x3xf32>, tensor<4x6x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @same_lower_1d(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1]
// CHECK-SAME: kernel_shape = [4]
// CHECK-SAME: output_padding = [1]
// CHECK-SAME: pads = [2, 1]
// CHECK-SAME: strides = [2]
// CHECK-SAME: -> tensor<2x6x6xf32>

// -----

func.func @same_upper_3d(%x: tensor<1x4x2x3x5xf32>, %w: tensor<4x6x4x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_UPPER", strides = [2, 2, 2], output_padding = [1, 1, 1]} : (tensor<1x4x2x3x5xf32>, tensor<4x6x4x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @same_upper_3d(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1, 1]
// CHECK-SAME: kernel_shape = [4, 4, 4]
// CHECK-SAME: output_padding = [1, 1, 1]
// CHECK-SAME: pads = [1, 1, 1, 2, 2, 2]
// CHECK-SAME: strides = [2, 2, 2]
// CHECK-SAME: -> tensor<1x4x6x10x6xf32>

// -----

func.func @dynamic_input_explicit_pads(%x: tensor<1x4x?x5xf32>, %w: tensor<4x6x3x3xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {pads = [1, 1, 1, 1]} : (tensor<1x4x?x5xf32>, tensor<4x6x3x3xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @dynamic_input_explicit_pads(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [1, 1]
// CHECK-SAME: kernel_shape = [3, 3]
// CHECK-SAME: output_padding = [0, 0]
// CHECK-SAME: pads = [1, 1, 1, 1]
// CHECK-SAME: strides = [1, 1]
// CHECK-SAME: -> tensor<1x?x5x6xf32>

// -----

func.func @kernel_attr(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x?x?xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {kernel_shape = [3, 3], dilations = [2, 1], strides = [1, 2], pads = [0, 1, 2, 0]} : (tensor<1x4x3x5xf32>, tensor<4x6x?x?xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @kernel_attr(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: dilations = [2, 1]
// CHECK-SAME: kernel_shape = [3, 3]
// CHECK-SAME: output_padding = [0, 0]
// CHECK-SAME: pads = [0, 1, 2, 0]
// CHECK-SAME: strides = [1, 2]
// CHECK-SAME: -> tensor<1x5x10x6xf32>

// -----

// A kernel smaller than the stride needs an explicit SAME output size even
// though there is no input padding to remove.
func.func @same_kernel_smaller_than_stride(%x: tensor<1x4x3x5xf32>, %w: tensor<4x6x1x1xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.ConvTranspose"(%x, %w, %none) {auto_pad = "SAME_UPPER", strides = [2, 2]} : (tensor<1x4x3x5xf32>, tensor<4x6x1x1xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
// CHECK-LABEL: func.func @same_kernel_smaller_than_stride(
// CHECK: "onnx.XFEConvTranspose"
// CHECK-SAME: kernel_shape = [1, 1]
// CHECK-SAME: output_shape = [6, 10]
// CHECK-SAME: pads = [0, 0, 0, 0]
// CHECK-SAME: -> tensor<1x6x10x6xf32>
