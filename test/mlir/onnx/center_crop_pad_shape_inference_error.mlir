// RUN: onnx-mlir-opt --shape-inference %s -split-input-file -verify-diagnostics

// -----

func.func @center_crop_pad_shape_rank(%input: tensor<2x3x9x4xf32>, %shape: tensor<1x2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{shape must be a rank-one tensor}}
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<1x2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// -----

func.func @center_crop_pad_shape_length(%input: tensor<2x3x9x4xf32>, %shape: tensor<1xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{shape length must match the number of axes}}
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<1xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// -----

func.func @center_crop_pad_axis_range(%input: tensor<2x3x9x4xf32>, %shape: tensor<1xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{axis is out of range for the input rank}}
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [4]} : (tensor<2x3x9x4xf32>, tensor<1xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// -----

func.func @center_crop_pad_duplicate_axes(%input: tensor<2x3x9x4xf32>, %shape: tensor<2xi64>) -> tensor<*xf32> {
  // expected-error @+1 {{axes must not contain duplicates}}
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, -2]} : (tensor<2x3x9x4xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}

// -----

func.func @center_crop_pad_negative_target(%input: tensor<2x3x9x4xf32>) -> tensor<*xf32> {
  %shape = "onnx.Constant"() {value = dense<[-1, 8]> : tensor<2xi64>} : () -> tensor<2xi64>
  // expected-error @+1 {{target dimensions must be nonnegative}}
  %result = "onnx.CenterCropPad"(%input, %shape) {axes = [2, 3]} : (tensor<2x3x9x4xf32>, tensor<2xi64>) -> tensor<*xf32>
  "onnx.Return"(%result) : (tensor<*xf32>) -> ()
}
