// RUN: onnx-mlir-opt --canonicalize --mlir-print-op-generic %s | FileCheck %s

// Preserve applicable policies and normalize ignored policies for bf16.
func.func @cast_bf16(%input: tensor<2xf32>) -> tensor<2xbf16> {
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "cast_bf16"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = bf16}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for i32.
func.func @cast_integer(%input: tensor<2xf32>) -> tensor<2xi32> {
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 0 : si64, tag = "kept", to = i32} : (tensor<2xf32>) -> tensor<2xi32>
  return %cast : tensor<2xi32>
}
// CHECK-LABEL: sym_name = "cast_integer"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = i32}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for f4E2M1FN.
func.func @cast_fp4(%input: tensor<2xf32>) -> tensor<2xf4E2M1FN> {
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 0 : si64, tag = "kept", to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
  return %cast : tensor<2xf4E2M1FN>
}
// CHECK-LABEL: sym_name = "cast_fp4"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = f4E2M1FN}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for f6E2M3FN.
func.func @cast_fp6(%input: tensor<2xf32>) -> tensor<2xf6E2M3FN> {
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f6E2M3FN} : (tensor<2xf32>) -> tensor<2xf6E2M3FN>
  return %cast : tensor<2xf6E2M3FN>
}
// CHECK-LABEL: sym_name = "cast_fp6"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = f6E2M3FN}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for f8E4M3FN.
func.func @cast_float8(%input: tensor<2xf32>) -> tensor<2xf8E4M3FN> {
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E4M3FN} : (tensor<2xf32>) -> tensor<2xf8E4M3FN>
  return %cast : tensor<2xf8E4M3FN>
}
// CHECK-LABEL: sym_name = "cast_float8"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 0 : si64, tag = "kept", to = f8E4M3FN}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for f8E8M0FNU.
func.func @cast_e8m0(%input: tensor<2xf32>) -> tensor<2xf8E8M0FNU> {
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
  return %cast : tensor<2xf8E8M0FNU>
}
// CHECK-LABEL: sym_name = "cast_e8m0"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E8M0FNU}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for bf16.
func.func @cast_round_only(%input: tensor<2xf32>) -> tensor<2xbf16> {
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 1 : si64, tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "cast_round_only"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = bf16}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for bf16.
func.func @cast_saturate_only(%input: tensor<2xf32>) -> tensor<2xbf16> {
  %cast = "onnx.Cast"(%input) {round_mode = "up", saturate = 0 : si64, tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "cast_saturate_only"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = bf16}
// CHECK: "func.return"(%[[CAST]])

// Preserve applicable policies and normalize ignored policies for bf16.
func.func @cast_defaults(%input: tensor<2xf32>) -> tensor<2xbf16> {
  %cast = "onnx.Cast"(%input) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "cast_defaults"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>):
// CHECK: %[[CAST:.*]] = "onnx.Cast"(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, tag = "kept", to = bf16}
// CHECK: "func.return"(%[[CAST]])


// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_bf16(%input: tensor<2xf32>, %target: tensor<*xbf16>) -> tensor<2xbf16> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "down", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "castlike_bf16"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xbf16>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_integer(%input: tensor<2xf32>, %target: tensor<*xi32>) -> tensor<2xi32> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xi32>) -> tensor<2xi32>
  return %cast : tensor<2xi32>
}
// CHECK-LABEL: sym_name = "castlike_integer"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xi32>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_fp4(%input: tensor<2xf32>, %target: tensor<*xf4E2M1FN>) -> tensor<2xf4E2M1FN> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf4E2M1FN>) -> tensor<2xf4E2M1FN>
  return %cast : tensor<2xf4E2M1FN>
}
// CHECK-LABEL: sym_name = "castlike_fp4"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xf4E2M1FN>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_float8(%input: tensor<2xf32>, %target: tensor<*xf8E4M3FN>) -> tensor<2xf8E4M3FN> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "down", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E4M3FN>) -> tensor<2xf8E4M3FN>
  return %cast : tensor<2xf8E4M3FN>
}
// CHECK-LABEL: sym_name = "castlike_float8"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xf8E4M3FN>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 0 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_e8m0(%input: tensor<2xf32>, %target: tensor<*xf8E8M0FNU>) -> tensor<2xf8E8M0FNU> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>
  return %cast : tensor<2xf8E8M0FNU>
}
// CHECK-LABEL: sym_name = "castlike_e8m0"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xf8E8M0FNU>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_saturate_only(%input: tensor<2xf32>, %target: tensor<*xbf16>) -> tensor<2xbf16> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "up", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "castlike_saturate_only"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xbf16>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_round_only(%input: tensor<2xf32>, %target: tensor<*xbf16>) -> tensor<2xbf16> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "down", saturate = 1 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "castlike_round_only"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xbf16>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])

// Normalize ignored CastLike policies using the unranked target operand.
func.func @castlike_defaults(%input: tensor<2xf32>, %target: tensor<*xbf16>) -> tensor<2xbf16> {
  %cast = "onnx.CastLike"(%input, %target) {round_mode = "up", saturate = 1 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
  return %cast : tensor<2xbf16>
}
// CHECK-LABEL: sym_name = "castlike_defaults"
// CHECK: ^bb0(%[[INPUT:.*]]: tensor<2xf32>, %[[TARGET:.*]]: tensor<*xbf16>):
// CHECK: %[[CAST:.*]] = "onnx.CastLike"(%[[INPUT]], %[[TARGET]]) {round_mode = "up", saturate = 1 : si64, tag = "kept"}
// CHECK: "func.return"(%[[CAST]])
