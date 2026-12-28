// RUN: onnx-mlir-opt %s -split-input-file -verify-diagnostics

func.func @invalid_mode(%arg0: tensor<*xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{Mode must be DCR or CRD}}
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64, mode = "invalid"} : (tensor<*xf32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}

// -----

func.func @zero_blocksize(%arg0: tensor<1x2x4x4xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{Blocksize must be positive}}
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 0 : si64} : (tensor<1x2x4x4xf32>) -> tensor<*xf32>
  onnx.Return %0 : tensor<*xf32>
}
