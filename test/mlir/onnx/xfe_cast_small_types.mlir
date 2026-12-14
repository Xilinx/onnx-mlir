// RUN: onnx-mlir-opt --canonicalize %s | FileCheck %s
// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s --check-prefixes=CHECK,ONNX

// Leave FP6 narrowing and widening unfolded until Constant supports FP6.
func.func @xfe_fp6e2m3_constants() -> (tensor<4xf6E2M3FN>, tensor<4xf32>) {
  %input = onnx.Constant dense<[0.0, 1.0, 1.5, 3.0]> : tensor<4xf32>
  %small = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f6E2M3FN} : (tensor<4xf32>) -> tensor<4xf6E2M3FN>
  %wide = "onnx.XFECast"(%small) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xf6E2M3FN>) -> tensor<4xf32>
  return %small, %wide : tensor<4xf6E2M3FN>, tensor<4xf32>
}
// CHECK-LABEL: func.func @xfe_fp6e2m3_constants
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[SMALL:.*]] = "onnx.XFECast"(%[[INPUT]]) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f6E2M3FN} : (tensor<4xf32>) -> tensor<4xf6E2M3FN>
// CHECK: %[[WIDE:.*]] = "onnx.XFECast"(%[[SMALL]]) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xf6E2M3FN>) -> tensor<4xf32>
// CHECK: return %[[SMALL]], %[[WIDE]]

// Leave FP6 narrowing and widening unfolded until Constant supports FP6.
func.func @xfe_fp6e3m2_constants() -> (tensor<4xf6E3M2FN>, tensor<4xf32>) {
  %input = onnx.Constant dense<[0.0, 1.0, 1.5, 3.0]> : tensor<4xf32>
  %small = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f6E3M2FN} : (tensor<4xf32>) -> tensor<4xf6E3M2FN>
  %wide = "onnx.XFECast"(%small) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xf6E3M2FN>) -> tensor<4xf32>
  return %small, %wide : tensor<4xf6E3M2FN>, tensor<4xf32>
}
// CHECK-LABEL: func.func @xfe_fp6e3m2_constants
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[SMALL:.*]] = "onnx.XFECast"(%[[INPUT]]) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f6E3M2FN} : (tensor<4xf32>) -> tensor<4xf6E3M2FN>
// CHECK: %[[WIDE:.*]] = "onnx.XFECast"(%[[SMALL]]) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xf6E3M2FN>) -> tensor<4xf32>
// CHECK: return %[[SMALL]], %[[WIDE]]

// Fold narrowing and widening with the i2 type.
func.func @xfe_int2_constants() -> (tensor<4xi2>, tensor<4xf32>) {
  %input = onnx.Constant dense<[-2.0, -1.0, 0.0, 1.0]> : tensor<4xf32>
  %small = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = i2} : (tensor<4xf32>) -> tensor<4xi2>
  %wide = "onnx.XFECast"(%small) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xi2>) -> tensor<4xf32>
  return %small, %wide : tensor<4xi2>, tensor<4xf32>
}
// CHECK-LABEL: func.func @xfe_int2_constants
// CHECK-DAG: %[[SMALL:.*]] = onnx.Constant dense<[-2, -1, 0, 1]> : tensor<4xi2>
// CHECK-DAG: %[[WIDE:.*]] = onnx.Constant dense<[-2.000000e+00, -1.000000e+00, 0.000000e+00, 1.000000e+00]> : tensor<4xf32>
// CHECK: return %[[SMALL]], %[[WIDE]]

// Fold narrowing and widening with the ui2 type.
func.func @xfe_uint2_constants() -> (tensor<4xui2>, tensor<4xf32>) {
  %input = onnx.Constant dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf32>
  %small = "onnx.XFECast"(%input) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = ui2} : (tensor<4xf32>) -> tensor<4xui2>
  %wide = "onnx.XFECast"(%small) {nan_mode = "propagate", round_mode = "nearest_even", saturation_mode = "none", to = f32} : (tensor<4xui2>) -> tensor<4xf32>
  return %small, %wide : tensor<4xui2>, tensor<4xf32>
}
// CHECK-LABEL: func.func @xfe_uint2_constants
// CHECK-DAG: %[[SMALL:.*]] = onnx.Constant dense<[0, 1, 2, 3]> : tensor<4xui2>
// CHECK-DAG: %[[WIDE:.*]] = onnx.Constant dense<[0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<4xf32>
// CHECK: return %[[SMALL]], %[[WIDE]]

// Leave ONNX FP6 Casts unfolded without creating an XFECast.
func.func @onnx_f6E2M3FN_constant() -> tensor<4xf6E2M3FN> {
  %input = onnx.Constant dense<[0.0, 1.0, 1.5, 3.0]> : tensor<4xf32>
  %result = "onnx.Cast"(%input) {to = f6E2M3FN} : (tensor<4xf32>) -> tensor<4xf6E2M3FN>
  return %result : tensor<4xf6E2M3FN>
}
// ONNX-LABEL: func.func @onnx_f6E2M3FN_constant
// ONNX: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// ONNX: %[[RESULT:.*]] = onnx.Cast(%[[INPUT]]) {to = f6E2M3FN} : (tensor<4xf32>) -> tensor<4xf6E2M3FN>
// ONNX: return %[[RESULT]]

// Leave ONNX FP6 Casts unfolded without creating an XFECast.
func.func @onnx_f6E3M2FN_constant() -> tensor<4xf6E3M2FN> {
  %input = onnx.Constant dense<[0.0, 1.0, 1.5, 3.0]> : tensor<4xf32>
  %result = "onnx.Cast"(%input) {to = f6E3M2FN} : (tensor<4xf32>) -> tensor<4xf6E3M2FN>
  return %result : tensor<4xf6E3M2FN>
}
// ONNX-LABEL: func.func @onnx_f6E3M2FN_constant
// ONNX: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// ONNX: %[[RESULT:.*]] = onnx.Cast(%[[INPUT]]) {to = f6E3M2FN} : (tensor<4xf32>) -> tensor<4xf6E3M2FN>
// ONNX: return %[[RESULT]]
