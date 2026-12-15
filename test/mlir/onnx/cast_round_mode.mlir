// RUN: onnx-mlir-opt --onnx-hybrid-transform="shape-inference=false canonicalization=false constant-propagation=false" %s | FileCheck %s --check-prefix=DECOMPOSE
// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s --check-prefix=CANONICALIZE

// CastLike decomposition preserves the E8M0 rounding and saturation attributes.
func.func @castlike_round_mode(%input: tensor<4xf32>, %target: tensor<1xf8E8M0FNU>) -> tensor<4xf8E8M0FNU> {
  %result = "onnx.CastLike"(%input, %target) {round_mode = "down", saturate = 0 : si64} : (tensor<4xf32>, tensor<1xf8E8M0FNU>) -> tensor<4xf8E8M0FNU>
  return %result : tensor<4xf8E8M0FNU>
}
// DECOMPOSE-LABEL: func.func @castlike_round_mode
// DECOMPOSE: onnx.Cast(%arg0) {round_mode = "down", saturate = 0 : si64, to = f8E8M0FNU}

// Moving Cast before Concat hides policies irrelevant to its f16 target.
func.func @cast_concat_round_mode(%a: tensor<2xf32>, %b: tensor<2xf32>) -> tensor<4xf16> {
  %concat = "onnx.Concat"(%a, %b) {axis = 0 : si64} : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  %cast = "onnx.Cast"(%concat) {round_mode = "down", saturate = 0 : si64, to = f16} : (tensor<4xf32>) -> tensor<4xf16>
  return %cast : tensor<4xf16>
}
// CANONICALIZE-LABEL: func.func @cast_concat_round_mode
// CANONICALIZE-DAG: %[[A:.*]] = onnx.Cast(%arg0) {to = f16}
// CANONICALIZE-DAG: %[[B:.*]] = onnx.Cast(%arg1) {to = f16}
// CANONICALIZE: "onnx.Concat"(%[[A]], %[[B]])

// Concat's current schema excludes E8M0, so keep the cast after Concat.
func.func @cast_concat_e8m0(%a: tensor<2xf32>, %b: tensor<2xf32>) -> tensor<4xf8E8M0FNU> {
  %concat = "onnx.Concat"(%a, %b) {axis = 0 : si64} : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  %cast = "onnx.Cast"(%concat) {round_mode = "down", to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CANONICALIZE-LABEL: func.func @cast_concat_e8m0
// CANONICALIZE: %[[CONCAT:.*]] = "onnx.Concat"(%arg0, %arg1)
// CANONICALIZE: onnx.Cast(%[[CONCAT]]) {round_mode = "down", saturate = 1 : si64, to = f8E8M0FNU}

// Slice's current schema excludes E8M0, so keep the cast after Slice.
func.func @cast_slice_e8m0(%input: tensor<4xf32>, %start: tensor<1xi64>, %end: tensor<1xi64>, %axes: tensor<1xi64>, %steps: tensor<1xi64>) -> tensor<2xf8E8M0FNU> {
  %slice = "onnx.Slice"(%input, %start, %end, %axes, %steps) : (tensor<4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2xf32>
  %cast = "onnx.Cast"(%slice) {round_mode = "down", to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
  return %cast : tensor<2xf8E8M0FNU>
}
// CANONICALIZE-LABEL: func.func @cast_slice_e8m0
// CANONICALIZE: %[[SLICE:.*]] = "onnx.Slice"(%arg0, %arg1, %arg2, %arg3, %arg4)
// CANONICALIZE: onnx.Cast(%[[SLICE]]) {round_mode = "down", saturate = 1 : si64, to = f8E8M0FNU}
