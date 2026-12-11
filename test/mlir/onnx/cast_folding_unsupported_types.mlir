// RUN: onnx-mlir-opt --constprop-onnx %s | FileCheck %s --implicit-check-not=onnx.XFECast

// Leave the fp4_input conversion unfolded instead of using excluded XFE types.
func.func @fp4_input() -> tensor<2xf32> {
  %input = onnx.Constant dense<[0.0, 1.5]> : tensor<2xf4E2M1FN>
  %cast = "onnx.Cast"(%input) {to = f32} : (tensor<2xf4E2M1FN>) -> tensor<2xf32>
  return %cast : tensor<2xf32>
}
// CHECK-LABEL: func.func @fp4_input()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<2xf4E2M1FN>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {to = f32} : (tensor<2xf4E2M1FN>) -> tensor<2xf32>
// CHECK: return %[[CAST]] : tensor<2xf32>

// Leave the e8m0_input conversion unfolded instead of using excluded XFE types.
func.func @e8m0_input() -> tensor<2xf32> {
  %input = onnx.Constant dense<[0xFF, 1.0]> : tensor<2xf8E8M0FNU>
  %cast = "onnx.Cast"(%input) {to = f32} : (tensor<2xf8E8M0FNU>) -> tensor<2xf32>
  return %cast : tensor<2xf32>
}
// CHECK-LABEL: func.func @e8m0_input()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<2xf8E8M0FNU>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {to = f32} : (tensor<2xf8E8M0FNU>) -> tensor<2xf32>
// CHECK: return %[[CAST]] : tensor<2xf32>

// Leave the fp4_output conversion unfolded instead of using excluded XFE types.
func.func @fp4_output() -> tensor<2xf4E2M1FN> {
  %input = onnx.Constant dense<[0.0, 1.5]> : tensor<2xf32>
  %cast = "onnx.Cast"(%input) {to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
  return %cast : tensor<2xf4E2M1FN>
}
// CHECK-LABEL: func.func @fp4_output()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<2xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {to = f4E2M1FN} : (tensor<2xf32>) -> tensor<2xf4E2M1FN>
// CHECK: return %[[CAST]] : tensor<2xf4E2M1FN>

// Leave the e8m0_up_0 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_up_0() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "up", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_up_0()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "up", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_up_1 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_up_1() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "up", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_up_1()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "up", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_down_0 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_down_0() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_down_0()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "down", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_down_1 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_down_1() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "down", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_down_1()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "down", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_nearest_0 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_nearest_0() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_nearest_0()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_nearest_1 conversion unfolded instead of using excluded XFE types.
func.func @e8m0_nearest_1() -> tensor<4xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.0E-40, 1.5, 3.4E38]> : tensor<4xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
  return %cast : tensor<4xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_nearest_1()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<4xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "nearest", saturate = 1 : si64, to = f8E8M0FNU} : (tensor<4xf32>) -> tensor<4xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<4xf8E8M0FNU>

// Leave the e8m0_dynamic conversion unfolded instead of using excluded XFE types.
func.func @e8m0_dynamic() -> tensor<?xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.5]> : tensor<2xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<?xf8E8M0FNU>
  return %cast : tensor<?xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_dynamic()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<2xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<?xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<?xf8E8M0FNU>

// Leave the e8m0_unranked conversion unfolded instead of using excluded XFE types.
func.func @e8m0_unranked() -> tensor<*xf8E8M0FNU> {
  %input = onnx.Constant dense<[0.0, 1.5]> : tensor<2xf32>
  %cast = "onnx.Cast"(%input) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<*xf8E8M0FNU>
  return %cast : tensor<*xf8E8M0FNU>
}
// CHECK-LABEL: func.func @e8m0_unranked()
// CHECK: %[[INPUT:.*]] = onnx.Constant {{.*}} : tensor<2xf32>
// CHECK: %[[CAST:.*]] = onnx.Cast(%[[INPUT]]) {round_mode = "nearest", saturate = 0 : si64, to = f8E8M0FNU} : (tensor<2xf32>) -> tensor<*xf8E8M0FNU>
// CHECK: return %[[CAST]] : tensor<*xf8E8M0FNU>
