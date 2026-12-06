// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=true --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s --check-prefixes=CHECK,UNSAFE
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s --check-prefixes=CHECK,STRICT

// -----

func.func @mul_reciprocal_f16(%x: tensor<2x3xf16>, %y: tensor<2x3xf16>) -> (tensor<2x3xf16>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf16>) -> tensor<2x3xf16>
  %z = "onnx.Mul"(%x, %r) : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  return %z : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @mul_reciprocal_f16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf16>, [[Y:%[^ )]+]]: tensor<2x3xf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<2x3xf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<2x3xf16>

// -----

func.func @div_reciprocal_f16(%x: tensor<2x3xf16>, %y: tensor<2x3xf16>) -> (tensor<2x3xf16>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf16>) -> tensor<2x3xf16>
  %z = "onnx.Div"(%x, %r) : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  return %z : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @div_reciprocal_f16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf16>, [[Y:%[^ )]+]]: tensor<2x3xf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<2x3xf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<2x3xf16>

// -----

func.func @reciprocal_reciprocal_f16(%x: tensor<2x3xf16>) -> tensor<2x3xf16> {
  %r = "onnx.Reciprocal"(%x) : (tensor<2x3xf16>) -> tensor<2x3xf16>
  %z = "onnx.Reciprocal"(%r) : (tensor<2x3xf16>) -> tensor<2x3xf16>
  return %z : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_f16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: return [[X]] : tensor<2x3xf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// STRICT: return [[Z]] : tensor<2x3xf16>

// -----

func.func @mul_reciprocal_bf16(%x: tensor<2x3xbf16>, %y: tensor<2x3xbf16>) -> (tensor<2x3xbf16>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
  %z = "onnx.Mul"(%x, %r) : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
  return %z : tensor<2x3xbf16>
}

// CHECK-LABEL: func.func @mul_reciprocal_bf16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xbf16>, [[Y:%[^ )]+]]: tensor<2x3xbf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<2x3xbf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<2x3xbf16>

// -----

func.func @div_reciprocal_bf16(%x: tensor<2x3xbf16>, %y: tensor<2x3xbf16>) -> (tensor<2x3xbf16>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
  %z = "onnx.Div"(%x, %r) : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
  return %z : tensor<2x3xbf16>
}

// CHECK-LABEL: func.func @div_reciprocal_bf16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xbf16>, [[Y:%[^ )]+]]: tensor<2x3xbf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<2x3xbf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<2x3xbf16>

// -----

func.func @reciprocal_reciprocal_bf16(%x: tensor<2x3xbf16>) -> tensor<2x3xbf16> {
  %r = "onnx.Reciprocal"(%x) : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
  %z = "onnx.Reciprocal"(%r) : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
  return %z : tensor<2x3xbf16>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_bf16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xbf16>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: return [[X]] : tensor<2x3xbf16>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// STRICT: return [[Z]] : tensor<2x3xbf16>

// -----

func.func @mul_reciprocal_f32(%x: tensor<?x3xf32>, %y: tensor<?x3xf32>) -> (tensor<?x3xf32>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  %z = "onnx.Mul"(%x, %r) : (tensor<?x3xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
  return %z : tensor<?x3xf32>
}

// CHECK-LABEL: func.func @mul_reciprocal_f32(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>, [[Y:%[^ )]+]]: tensor<?x3xf32>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<?x3xf32>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<?x3xf32>

// -----

func.func @div_reciprocal_f32(%x: tensor<?x3xf32>, %y: tensor<?x3xf32>) -> (tensor<?x3xf32>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  %z = "onnx.Div"(%x, %r) : (tensor<?x3xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
  return %z : tensor<?x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_f32(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>, [[Y:%[^ )]+]]: tensor<?x3xf32>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<?x3xf32>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<?x3xf32>

// -----

func.func @reciprocal_reciprocal_f32(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %r = "onnx.Reciprocal"(%x) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  %z = "onnx.Reciprocal"(%r) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  return %z : tensor<?x3xf32>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_f32(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: return [[X]] : tensor<?x3xf32>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// STRICT: return [[Z]] : tensor<?x3xf32>

// -----

func.func @mul_reciprocal_f64(%x: tensor<*xf64>, %y: tensor<*xf64>) -> (tensor<*xf64>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<*xf64>) -> tensor<*xf64>
  %z = "onnx.Mul"(%x, %r) : (tensor<*xf64>, tensor<*xf64>) -> tensor<*xf64>
  return %z : tensor<*xf64>
}

// CHECK-LABEL: func.func @mul_reciprocal_f64(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<*xf64>, [[Y:%[^ )]+]]: tensor<*xf64>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<*xf64>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<*xf64>

// -----

func.func @div_reciprocal_f64(%x: tensor<*xf64>, %y: tensor<*xf64>) -> (tensor<*xf64>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<*xf64>) -> tensor<*xf64>
  %z = "onnx.Div"(%x, %r) : (tensor<*xf64>, tensor<*xf64>) -> tensor<*xf64>
  return %z : tensor<*xf64>
}

// CHECK-LABEL: func.func @div_reciprocal_f64(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<*xf64>, [[Y:%[^ )]+]]: tensor<*xf64>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<*xf64>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// STRICT: return [[Z]] : tensor<*xf64>

// -----

func.func @reciprocal_reciprocal_f64(%x: tensor<*xf64>) -> tensor<*xf64> {
  %r = "onnx.Reciprocal"(%x) : (tensor<*xf64>) -> tensor<*xf64>
  %z = "onnx.Reciprocal"(%r) : (tensor<*xf64>) -> tensor<*xf64>
  return %z : tensor<*xf64>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_f64(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<*xf64>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: return [[X]] : tensor<*xf64>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// STRICT: return [[Z]] : tensor<*xf64>

// -----

func.func @mul_reciprocal_left_broadcast(%x: tensor<2x3xf32>, %y: tensor<3xf32>) -> (tensor<2x3xf32>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<3xf32>) -> tensor<3xf32>
  %z = "onnx.Mul"(%r, %x) : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %z : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_reciprocal_left_broadcast(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>, [[Y:%[^ )]+]]: tensor<3xf32>
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[Y]])
// UNSAFE: return [[Z]] : tensor<2x3xf32>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Mul"([[R]], [[X]])
// STRICT: return [[Z]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_shared(%x: tensor<2x3xf32>, %y: tensor<1x3xf32>) -> (tensor<2x3xf32>, tensor<1x3xf32>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<1x3xf32>) -> tensor<1x3xf32>
  %z = "onnx.Div"(%x, %r) : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  return %z, %r : tensor<2x3xf32>, tensor<1x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_shared(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>, [[Y:%[^ )]+]]: tensor<1x3xf32>
// UNSAFE: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// UNSAFE: return [[Z]], [[R]] : tensor<2x3xf32>, tensor<1x3xf32>
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// STRICT: return [[Z]], [[R]] : tensor<2x3xf32>, tensor<1x3xf32>

// -----

func.func @div_reciprocal_numerator(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> (tensor<2x3xf32>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %z = "onnx.Div"(%r, %x) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %z : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>, [[Y:%[^ )]+]]: tensor<2x3xf32>
// UNSAFE-NOT: "onnx.Div"
// UNSAFE: [[PRODUCT:%[^ ]+]] = "onnx.Mul"([[Y]], [[X]])
// UNSAFE: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[PRODUCT]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[Z:%[^ ]+]] = "onnx.Div"([[R]], [[X]])
// CHECK: return [[Z]] : tensor<2x3xf32>

// -----

func.func @mul_reciprocal_quantized(%x: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, %y: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  %z = "onnx.Mul"(%x, %r) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  return %z : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
}

// CHECK-LABEL: func.func @mul_reciprocal_quantized(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, [[Y:%[^ )]+]]: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// CHECK: return [[Z]] : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>

// -----

func.func @div_reciprocal_quantized(%x: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, %y: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) {
  %r = "onnx.Reciprocal"(%y) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  %z = "onnx.Div"(%x, %r) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  return %z : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
}

// CHECK-LABEL: func.func @div_reciprocal_quantized(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>, [[Y:%[^ )]+]]: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK: [[Z:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// CHECK: return [[Z]] : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>

// -----

func.func @reciprocal_reciprocal_quantized(%x: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>> {
  %r = "onnx.Reciprocal"(%x) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  %z = "onnx.Reciprocal"(%r) : (tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>) -> tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
  return %z : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_quantized(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// CHECK: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// CHECK: return [[Z]] : tensor<2x!quant.uniform<i8:f32, 2.000000e-02>>

// -----

func.func @reciprocal_reciprocal_shape_refinement(%x: tensor<?x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Reciprocal"(%x) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  %z = "onnx.Reciprocal"(%r) : (tensor<?x3xf32>) -> tensor<2x3xf32>
  return %z : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @reciprocal_reciprocal_shape_refinement(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// CHECK: [[Z:%[^ ]+]] = "onnx.Reciprocal"([[R]])
// CHECK: return [[Z]] : tensor<2x3xf32>

// -----

func.func @mul_reciprocal_shape_refinement(%x: tensor<2x3xf32>, %y: tensor<?x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Reciprocal"(%y) : (tensor<?x3xf32>) -> tensor<2x3xf32>
  %z = "onnx.Mul"(%x, %r) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %z : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_reciprocal_shape_refinement(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>, [[Y:%[^ )]+]]: tensor<?x3xf32>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK: [[Z:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// CHECK: return [[Z]] : tensor<2x3xf32>

// -----

func.func @mul_reciprocal_constant(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Constant"() {value = dense<2.0> : tensor<2x3xf32>} : () -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Mul"(%x, %r) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_reciprocal_constant(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = onnx.Constant
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK-NOT: "onnx.Div"
// CHECK: [[OUT:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @mul_swapped_reciprocal_constant(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Constant"() {value = dense<2.0> : tensor<2x3xf32>} : () -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Mul"(%r, %x) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_swapped_reciprocal_constant(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = onnx.Constant
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK-NOT: "onnx.Div"
// CHECK: [[OUT:%[^ ]+]] = "onnx.Mul"([[R]], [[X]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_constant(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Constant"() {value = dense<2.0> : tensor<2x3xf32>} : () -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Div"(%x, %r) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_constant(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = onnx.Constant
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[OUT:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[OUT:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @mul_reciprocal_sqrt(%x: tensor<2x3xf32>, %z: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Sqrt"(%z) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Mul"(%x, %r) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_reciprocal_sqrt(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = "onnx.Sqrt"
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK-NOT: "onnx.Div"
// CHECK: [[OUT:%[^ ]+]] = "onnx.Mul"([[X]], [[R]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @mul_swapped_reciprocal_sqrt(%x: tensor<2x3xf32>, %z: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Sqrt"(%z) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Mul"(%r, %x) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @mul_swapped_reciprocal_sqrt(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = "onnx.Sqrt"
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// CHECK-NOT: "onnx.Div"
// CHECK: [[OUT:%[^ ]+]] = "onnx.Mul"([[R]], [[X]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_sqrt(%x: tensor<2x3xf32>, %z: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %y = "onnx.Sqrt"(%z) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%y) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Div"(%x, %r) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_sqrt(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf32>
// CHECK: [[Y:%[^ ]+]] = "onnx.Sqrt"
// UNSAFE-NOT: "onnx.Reciprocal"
// UNSAFE: [[OUT:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[Y]])
// STRICT: [[OUT:%[^ ]+]] = "onnx.Div"([[X]], [[R]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_numerator_f16(%x: tensor<2x3xf16>, %y: tensor<2x3xf16>) -> tensor<2x3xf16> {
  %r = "onnx.Reciprocal"(%x) : (tensor<2x3xf16>) -> tensor<2x3xf16>
  %out = "onnx.Div"(%r, %y) : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  return %out : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator_f16(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x3xf16>, [[Y:%[^ )]+]]: tensor<2x3xf16>
// UNSAFE-NOT: "onnx.Div"
// UNSAFE: [[PRODUCT:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]]) : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
// UNSAFE: [[OUT:%[^ ]+]] = "onnx.Reciprocal"([[PRODUCT]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[OUT:%[^ ]+]] = "onnx.Div"([[R]], [[Y]])
// CHECK: return [[OUT]] : tensor<2x3xf16>

// -----

func.func @div_reciprocal_numerator_broadcast(%x: tensor<2x1xf32>, %y: tensor<1x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Reciprocal"(%x) : (tensor<2x1xf32>) -> tensor<2x1xf32>
  %out = "onnx.Div"(%r, %y) : (tensor<2x1xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator_broadcast(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<2x1xf32>, [[Y:%[^ )]+]]: tensor<1x3xf32>
// UNSAFE-NOT: "onnx.Div"
// UNSAFE: [[PRODUCT:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]]) : (tensor<2x1xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
// UNSAFE: [[OUT:%[^ ]+]] = "onnx.Reciprocal"([[PRODUCT]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[OUT:%[^ ]+]] = "onnx.Div"([[R]], [[Y]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_numerator_dynamic(%x: tensor<?x3xf32>, %y: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %r = "onnx.Reciprocal"(%x) : (tensor<?x3xf32>) -> tensor<?x3xf32>
  %out = "onnx.Div"(%r, %y) : (tensor<?x3xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
  return %out : tensor<?x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator_dynamic(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>, [[Y:%[^ )]+]]: tensor<?x3xf32>
// UNSAFE-NOT: "onnx.Div"
// UNSAFE: [[PRODUCT:%[^ ]+]] = "onnx.Mul"([[X]], [[Y]]) : (tensor<?x3xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
// UNSAFE: [[OUT:%[^ ]+]] = "onnx.Reciprocal"([[PRODUCT]])
// STRICT: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// STRICT: [[OUT:%[^ ]+]] = "onnx.Div"([[R]], [[Y]])
// CHECK: return [[OUT]] : tensor<?x3xf32>

// -----

func.func @div_reciprocal_numerator_shape_refinement(%x: tensor<?x3xf32>, %y: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Reciprocal"(%x) : (tensor<?x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Div"(%r, %y) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator_shape_refinement(
// CHECK-SAME: [[X:%[^ ]+]]: tensor<?x3xf32>, [[Y:%[^ )]+]]: tensor<2x3xf32>
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// CHECK: [[OUT:%[^ ]+]] = "onnx.Div"([[R]], [[Y]])
// CHECK: return [[OUT]] : tensor<2x3xf32>

// -----

func.func @div_reciprocal_numerator_sqrt(%z: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %x = "onnx.Sqrt"(%z) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %r = "onnx.Reciprocal"(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %out = "onnx.Div"(%r, %y) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @div_reciprocal_numerator_sqrt(
// CHECK-SAME: [[Z:%[^ ]+]]: tensor<2x3xf32>, [[Y:%[^ )]+]]: tensor<2x3xf32>
// CHECK: [[X:%[^ ]+]] = "onnx.Sqrt"([[Z]])
// CHECK: [[R:%[^ ]+]] = "onnx.Reciprocal"([[X]])
// CHECK: [[OUT:%[^ ]+]] = "onnx.Div"([[R]], [[Y]])
// CHECK: return [[OUT]] : tensor<2x3xf32>
