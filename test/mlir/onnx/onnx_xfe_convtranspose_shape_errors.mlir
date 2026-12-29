// RUN: onnx-mlir-opt %s --shape-inference -split-input-file -verify-diagnostics

// -----

func.func @xfe_convtranspose_negative_output(%x: tensor<1x3x5x4xf32>, %w: tensor<6x4x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error@+1 {{computed output spatial dimension must be nonnegative}}
  %0 = "onnx.XFEConvTranspose"(%x, %w, %none) {pads = [5, 0, 4, 0]} : (tensor<1x3x5x4xf32>, tensor<6x4x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

func.func @xfe_convtranspose_minus_one_output(%x: tensor<1x3x5x4xf32>, %w: tensor<6x4x4x4xf32>) -> tensor<*xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  // expected-error@+1 {{computed output spatial dimension must be nonnegative}}
  %0 = "onnx.XFEConvTranspose"(%x, %w, %none) {pads = [3, 0, 4, 0]} : (tensor<1x3x5x4xf32>, tensor<6x4x4x4xf32>, none) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}
