// RUN: onnx-mlir-opt --split-input-file --verify-diagnostics %s

// XFECast excludes f4E2M1FN as an input type.
func.func @xfe_fp4_input(%input: tensor<2xf4E2M1FN>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.XFECast' op operand #0 must be}}
  %result = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<2xf4E2M1FN>) -> tensor<2xf32>
  return %result : tensor<2xf32>
}

// -----

// XFECast excludes f4E2M1FN as an output type.
func.func @xfe_fp4_output(%input: tensor<2xf32>) -> tensor<2xf4E2M1FN> {
  // expected-error @+1 {{'onnx.XFECast' op result #0 must be}}
  %result = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
  return %result : tensor<2xf4E2M1FN>
}

// -----

// XFECast excludes f8E8M0FNU as an input type.
func.func @xfe_e8m0_input(%input: tensor<2xf8E8M0FNU>) -> tensor<2xf32> {
  // expected-error @+1 {{'onnx.XFECast' op operand #0 must be}}
  %result = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<2xf8E8M0FNU>) -> tensor<2xf32>
  return %result : tensor<2xf32>
}

// -----

// XFECast excludes f8E8M0FNU as an output type.
func.func @xfe_e8m0_output(%input: tensor<2xf32>) -> tensor<2xf8E8M0FNU> {
  // expected-error @+1 {{'onnx.XFECast' op result #0 must be}}
  %result = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
  return %result : tensor<2xf8E8M0FNU>
}
