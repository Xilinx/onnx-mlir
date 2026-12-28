// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=true --canonicalize %s --split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --canonicalize %s --split-input-file | FileCheck %s --check-prefix=STRICT

func.func @max_identity(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %bound = onnx.Constant dense<0xFF800000> : tensor<f32>
  %out = "onnx.Max"(%bound, %x) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @max_identity(
// CHECK-NEXT: return %arg0
// STRICT-LABEL: func.func @max_identity(
// STRICT: "onnx.Max"
// STRICT-NEXT: return

// -----

func.func @min_identity(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %bound = onnx.Constant dense<0x7F800000> : tensor<f32>
  %out = "onnx.Min"(%bound, %x) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @min_identity(
// CHECK-NEXT: return %arg0
// STRICT-LABEL: func.func @min_identity(
// STRICT: "onnx.Min"
// STRICT-NEXT: return

// -----

func.func @max_splat(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %bound = onnx.Constant dense<0xFF800000> : tensor<1x4xf32>
  %out = "onnx.Max"(%bound, %x) : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @max_splat(
// CHECK-NEXT: return %arg0
// STRICT-LABEL: func.func @max_splat(
// STRICT: "onnx.Max"
// STRICT-NEXT: return

// -----

func.func @max_positive(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %bound = onnx.Constant dense<0x7F800000> : tensor<f32>
  %out = "onnx.Max"(%bound, %x) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @max_positive(
// CHECK: "onnx.Max"
// CHECK-NEXT: return
// STRICT-LABEL: func.func @max_positive(
// STRICT: "onnx.Max"
// STRICT-NEXT: return

// -----

func.func @min_negative(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %bound = onnx.Constant dense<0xFF800000> : tensor<f32>
  %out = "onnx.Min"(%bound, %x) : (tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %out : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @min_negative(
// CHECK: "onnx.Min"
// CHECK-NEXT: return
// STRICT-LABEL: func.func @min_negative(
// STRICT: "onnx.Min"
// STRICT-NEXT: return

// -----

func.func @rank_change(%x: tensor<2x4xf32>) -> tensor<1x2x4xf32> {
  %bound = onnx.Constant dense<0xFF800000> : tensor<1x2x4xf32>
  %out = "onnx.Max"(%bound, %x) : (tensor<1x2x4xf32>, tensor<2x4xf32>) -> tensor<1x2x4xf32>
  return %out : tensor<1x2x4xf32>
}

// CHECK-LABEL: func.func @rank_change(
// CHECK: "onnx.Max"
// CHECK-NEXT: return
// STRICT-LABEL: func.func @rank_change(
// STRICT: "onnx.Max"
// STRICT-NEXT: return

// -----

// Equal dynamic result types do not prove that broadcasting preserves shape.
func.func @dynamic_expansion(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %bound = onnx.Constant dense<0xFF800000> : tensor<2x1xf32>
  %out = "onnx.Max"(%x, %bound) : (tensor<?x4xf32>, tensor<2x1xf32>) -> tensor<?x4xf32>
  return %out : tensor<?x4xf32>
}
// CHECK-LABEL: func.func @dynamic_expansion(
// CHECK: "onnx.Max"
// CHECK-NEXT: return
// STRICT-LABEL: func.func @dynamic_expansion(
// STRICT: "onnx.Max"
// STRICT-NEXT: return
