// RUN: onnx-mlir-opt --shape-inference %s -split-input-file | FileCheck %s

// -----

func.func @center_crop_pad_all_axes(%input: tensor<2x9x4xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[4, 5, 6]> : tensor<3xi64>} : () -> tensor<3xi64>
  %result = "onnx.CenterCropPad"(%input, %shape) : (tensor<2x9x4xf32>, tensor<3xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_all_axes(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<4x5x6xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<4x5x6xf32>

// -----

func.func @center_crop_pad_selected_axes(%input: tensor<2x3x9x4xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[5, 8]> : tensor<2xi64>} : () -> tensor<2xi64>
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_selected_axes(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<2x3x5x8xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<2x3x5x8xf32>

// -----

func.func @center_crop_pad_negative_reordered_axes(%input: tensor<?x3x?x4xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[8, 5]> : tensor<2xi32>} : () -> tensor<2xi32>
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [-1, -2]} : (tensor<?x3x?x4xf32>, tensor<2xi32>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_negative_reordered_axes(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<?x3x5x8xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<?x3x5x8xf32>

// -----

func.func @center_crop_pad_runtime_shape(%input: tensor<2x3x9x4xf32>, %shape: tensor<2xi64>) -> tensor<*xf32> {
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_runtime_shape(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<2x3x?x?xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<2x3x?x?xf32>

// -----

func.func @center_crop_pad_dynamic_shape_length(%input: tensor<2x3x9x4xf32>, %shape: tensor<?xi64>) -> tensor<*xf32> {
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<?xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_dynamic_shape_length(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<2x3x?x?xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<2x3x?x?xf32>

// -----

func.func @center_crop_pad_unranked_input(%input: tensor<*xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[5, 8]> : tensor<2xi64>} : () -> tensor<2xi64>
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<*xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_unranked_input(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<*xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<*xf32>

// -----

func.func @center_crop_pad_zero_dimension(%input: tensor<2x9xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[0, 5]> : tensor<2xi64>} : () -> tensor<2xi64>
  %result = "onnx.CenterCropPad"(%input, %shape) : (tensor<2x9xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_zero_dimension(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<0x5xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<0x5xf32>

// -----

func.func @center_crop_pad_empty_axes(%input: tensor<2x9xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[]> : tensor<0xi64>} : () -> tensor<0xi64>
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = []} : (tensor<2x9xf32>, tensor<0xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @center_crop_pad_empty_axes(
// CHECK: [[RESULT:%.+]] = "onnx.CenterCropPad"
// CHECK-SAME: -> tensor<2x9xf32>
// CHECK: onnx.Return [[RESULT]] : tensor<2x9xf32>
