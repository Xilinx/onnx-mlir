// RUN: onnx-mlir-opt %s --recompose-onnx --split-input-file | FileCheck %s
// RUN: onnx-mlir-opt %s --unsafe-fp-math-optimizations=false --recompose-onnx --split-input-file | FileCheck %s

func.func @expanding_offset(%x: tensor<1x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<2x4xf32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @expanding_offset(
// CHECK-NOT: "onnx.Gelu"
// CHECK: "onnx.Tanh"
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]]

// -----

func.func @dynamic_expanding_coefficient(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<2x1xf32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<f32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<?x4xf32>, tensor<2x1xf32>) -> tensor<?x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<?x4xf32>) -> tensor<?x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}

// CHECK-LABEL: func.func @dynamic_expanding_coefficient(
// CHECK-NOT: "onnx.Gelu"
// CHECK: "onnx.Tanh"
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]]

// -----

func.func @rank_expanding_exponent(%x: tensor<2x4xf32>) -> tensor<1x2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<f32>
  %three = onnx.Constant dense<3.0> : tensor<1x1x1xf32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<2x4xf32>, tensor<1x1x1xf32>) -> tensor<1x2x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<2x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  return %result : tensor<1x2x4xf32>
}

// CHECK-LABEL: func.func @rank_expanding_exponent(
// CHECK-NOT: "onnx.Gelu"
// CHECK: "onnx.Tanh"
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]]

// -----

func.func @expanding_tanh_scale(%x: tensor<1x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<2x1xf32>
  %offset = onnx.Constant dense<0.5> : tensor<f32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<1x4xf32>) -> tensor<1x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<1x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @expanding_tanh_scale(
// CHECK-NOT: "onnx.Gelu"
// CHECK: "onnx.Tanh"
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]]

// -----

func.func @expanding_argument_scale(%x: tensor<1x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<2x1xf32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<f32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<1x4xf32>, tensor<f32>) -> tensor<1x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<1x4xf32>, tensor<2x1xf32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @expanding_argument_scale(
// CHECK-NOT: "onnx.Gelu"
// CHECK: "onnx.Tanh"
// CHECK-NOT: "onnx.Gelu"
// CHECK: [[ACTIVATION:%.+]] = "onnx.Add"
// CHECK: [[OUT:%.+]] = "onnx.Mul"(%arg0, [[ACTIVATION]])
// CHECK-NOT: "onnx.Gelu"
// CHECK-NEXT: return [[OUT]]

// -----

func.func @shape_preserving_splats(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<1x4xf32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
  %scaled = "onnx.Mul"(%c, %cube) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %argument = "onnx.Mul"(%k, %sum) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<2x4xf32>) -> tensor<2x4xf32>
  %half_tanh = "onnx.Mul"(%half, %tanh) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %activation = "onnx.Add"(%offset, %half_tanh) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %result = "onnx.Mul"(%activation, %x) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @shape_preserving_splats(
// CHECK: [[OUT:%.+]] = "onnx.Gelu"(%arg0) {approximate = "tanh"}
// CHECK-NEXT: return [[OUT]]

// -----

func.func @dynamic_scalar_coefficients(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %c = onnx.Constant dense<0.044715> : tensor<f32>
  %k = onnx.Constant dense<0.797884583> : tensor<f32>
  %half = onnx.Constant dense<0.5> : tensor<f32>
  %offset = onnx.Constant dense<0.5> : tensor<f32>
  %three = onnx.Constant dense<3.0> : tensor<f32>
  %cube = "onnx.Pow"(%x, %three) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %tanh = "onnx.Tanh"(%argument) : (tensor<?x4xf32>) -> tensor<?x4xf32>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<?x4xf32>, tensor<f32>) -> tensor<?x4xf32>
  %result = "onnx.Mul"(%x, %activation) : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_coefficients(
// CHECK: [[OUT:%.+]] = "onnx.Gelu"(%arg0) {approximate = "tanh"}
// CHECK-NEXT: return [[OUT]]

// -----

func.func @scalar_coefficients_f16(%x: tensor<2x4xf16>) -> tensor<2x4xf16> {
  %c = onnx.Constant dense<0.044715> : tensor<f16>
  %k = onnx.Constant dense<0.797884583> : tensor<f16>
  %half = onnx.Constant dense<0.5> : tensor<f16>
  %offset = onnx.Constant dense<0.5> : tensor<f16>
  %three = onnx.Constant dense<3.0> : tensor<f16>
  %cube = "onnx.Pow"(%x, %three) : (tensor<2x4xf16>, tensor<f16>) -> tensor<2x4xf16>
  %scaled = "onnx.Mul"(%cube, %c) : (tensor<2x4xf16>, tensor<f16>) -> tensor<2x4xf16>
  %sum = "onnx.Add"(%x, %scaled) : (tensor<2x4xf16>, tensor<2x4xf16>) -> tensor<2x4xf16>
  %argument = "onnx.Mul"(%sum, %k) : (tensor<2x4xf16>, tensor<f16>) -> tensor<2x4xf16>
  %tanh = "onnx.Tanh"(%argument) : (tensor<2x4xf16>) -> tensor<2x4xf16>
  %half_tanh = "onnx.Mul"(%tanh, %half) : (tensor<2x4xf16>, tensor<f16>) -> tensor<2x4xf16>
  %activation = "onnx.Add"(%half_tanh, %offset) : (tensor<2x4xf16>, tensor<f16>) -> tensor<2x4xf16>
  %result = "onnx.Mul"(%x, %activation) : (tensor<2x4xf16>, tensor<2x4xf16>) -> tensor<2x4xf16>
  return %result : tensor<2x4xf16>
}

// CHECK-LABEL: func.func @scalar_coefficients_f16(
// CHECK: [[OUT:%.+]] = "onnx.Gelu"(%arg0) {approximate = "tanh"} : (tensor<2x4xf16>) -> tensor<2x4xf16>
// CHECK-NEXT: return [[OUT]]
