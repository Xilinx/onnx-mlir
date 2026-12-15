// RUN: onnx-mlir-opt %s | FileCheck %s
// RUN: onnx-mlir-opt %s | onnx-mlir-opt | FileCheck %s
// RUN: onnx-mlir-opt --mlir-print-op-generic %s | FileCheck %s --check-prefix=RAW

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_bf16(%input: tensor<2xf32>, %target: tensor<*xbf16>) -> (tensor<2xbf16>, tensor<2xbf16>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
  return %a, %b : tensor<2xbf16>, tensor<2xbf16>
}
// CHECK-LABEL: func.func @cast_bf16(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = bf16} : (tensor<2xf32>) -> tensor<2xbf16>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xbf16>) -> tensor<2xbf16>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = bf16}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_f16(%input: tensor<2xf32>, %target: tensor<*xf16>) -> (tensor<2xf16>, tensor<2xf16>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f16} : (tensor<2xf32>) -> tensor<2xf16>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf16>) -> tensor<2xf16>
  return %a, %b : tensor<2xf16>, tensor<2xf16>
}
// CHECK-LABEL: func.func @cast_f16(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = f16} : (tensor<2xf32>) -> tensor<2xf16>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xf16>) -> tensor<2xf16>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f16}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_f32(%input: tensor<2xf32>, %target: tensor<*xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f32} : (tensor<2xf32>) -> tensor<2xf32>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf32>) -> tensor<2xf32>
  return %a, %b : tensor<2xf32>, tensor<2xf32>
}
// CHECK-LABEL: func.func @cast_f32(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = f32} : (tensor<2xf32>) -> tensor<2xf32>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xf32>) -> tensor<2xf32>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f32}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_f64(%input: tensor<2xf32>, %target: tensor<*xf64>) -> (tensor<2xf64>, tensor<2xf64>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f64} : (tensor<2xf32>) -> tensor<2xf64>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf64>) -> tensor<2xf64>
  return %a, %b : tensor<2xf64>, tensor<2xf64>
}
// CHECK-LABEL: func.func @cast_f64(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = f64} : (tensor<2xf32>) -> tensor<2xf64>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xf64>) -> tensor<2xf64>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f64}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_integer(%input: tensor<2xf32>, %target: tensor<*xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = i32} : (tensor<2xf32>) -> tensor<2xi32>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xi32>) -> tensor<2xi32>
  return %a, %b : tensor<2xi32>, tensor<2xi32>
}
// CHECK-LABEL: func.func @cast_integer(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = i32} : (tensor<2xf32>) -> tensor<2xi32>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xi32>) -> tensor<2xi32>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = i32}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_fp4(%input: tensor<2xf32>, %target: tensor<*xf4E2M1FN>) -> (tensor<2xf4E2M1FN>, tensor<2xf4E2M1FN>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf4E2M1FN>) -> tensor<2xf4E2M1FN>
  return %a, %b : tensor<2xf4E2M1FN>, tensor<2xf4E2M1FN>
}
// CHECK-LABEL: func.func @cast_fp4(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {tag = "kept"} : (tensor<2xf32>, tensor<*xf4E2M1FN>) -> tensor<2xf4E2M1FN>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f4E2M1FN}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_fp6(%input: tensor<2xf32>, %target: tensor<*xf6E2M3FN>) -> tensor<2xf6E2M3FN> {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f6E2M3FN} : (tensor<2xf32>) -> tensor<2xf6E2M3FN>
  return %a : tensor<2xf6E2M3FN>
}
// CHECK-LABEL: func.func @cast_fp6(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {tag = "kept", to = f6E2M3FN} : (tensor<2xf32>) -> tensor<2xf6E2M3FN>
// CHECK: return %[[A]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f6E2M3FN}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_float8(%input: tensor<2xf32>, %target: tensor<*xf8E4M3FN>) -> (tensor<2xf8E4M3FN>, tensor<2xf8E4M3FN>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E4M3FN} : (tensor<2xf32>) -> tensor<2xf8E4M3FN>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E4M3FN>) -> tensor<2xf8E4M3FN>
  return %a, %b : tensor<2xf8E4M3FN>, tensor<2xf8E4M3FN>
}
// CHECK-LABEL: func.func @cast_float8(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {saturate = 0 : si64, tag = "kept", to = f8E4M3FN} : (tensor<2xf32>) -> tensor<2xf8E4M3FN>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E4M3FN>) -> tensor<2xf8E4M3FN>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E4M3FN}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}

// E8M0 displays rounding; float8 displays saturation; other attributes stay visible.
func.func @cast_e8m0(%input: tensor<2xf32>, %target: tensor<*xf8E8M0FNU>) -> (tensor<2xf8E8M0FNU>, tensor<2xf8E8M0FNU>) {
  %a = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
  %b = "onnx.CastLike"(%input, %target) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>
  return %a, %b : tensor<2xf8E8M0FNU>, tensor<2xf8E8M0FNU>
}
// CHECK-LABEL: func.func @cast_e8m0(
// CHECK: %[[A:.*]] = onnx.Cast(%arg0) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
// CHECK: %[[B:.*]] = onnx.CastLike(%arg0, %arg1) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"} : (tensor<2xf32>, tensor<*xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>
// CHECK: return %[[A]], %[[B]]
// RAW: "onnx.Cast"({{.*}}) {round_mode = "down", saturate = 0 : si64, tag = "kept", to = f8E8M0FNU}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "nearest", saturate = 0 : si64, tag = "kept"}
// Relevant default attributes remain visible for E8M0.
func.func @cast_e8m0_defaults(%input: tensor<2xf32>, %target: tensor<2xf8E8M0FNU>) -> (tensor<2xf8E8M0FNU>, tensor<2xf8E8M0FNU>) {
  %a = "onnx.Cast"(%input) {to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<2xf8E8M0FNU>
  %b = "onnx.CastLike"(%input, %target) : (tensor<2xf32>, tensor<2xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>
  return %a, %b : tensor<2xf8E8M0FNU>, tensor<2xf8E8M0FNU>
}
// CHECK-LABEL: func.func @cast_e8m0_defaults(
// CHECK: onnx.Cast(%arg0) {round_mode = "up", saturate = 1 : si64, to = f8E8M0FNU}
// CHECK: onnx.CastLike(%arg0, %arg1) {round_mode = "up", saturate = 1 : si64}
// RAW: "onnx.Cast"({{.*}}) {round_mode = "up", saturate = 1 : si64, to = f8E8M0FNU}
// RAW: "onnx.CastLike"({{.*}}) {round_mode = "up", saturate = 1 : si64}
