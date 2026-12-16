// RUN: onnx-mlir-opt --shape-inference --convert-onnx-to-krnl %s -split-input-file | FileCheck %s

// -----

func.func @float_mod(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %r = "onnx.Mod"(%a, %b) {fmod = 0 : si64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @float_mod(
// CHECK-DAG: [[REM:%.+]] = arith.remf [[A:%.+]], [[B:%.+]] : f32
// CHECK-DAG: [[ZERO:%.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: [[ISZERO:%.+]] = arith.cmpf oeq, [[REM]], [[ZERO]] : f32
// CHECK-DAG: [[REMNEG:%.+]] = arith.cmpf olt, [[REM]], [[ZERO]] : f32
// CHECK-DAG: [[DIVNEG:%.+]] = arith.cmpf olt, [[B]], [[ZERO]] : f32
// CHECK-DAG: [[DIFFER:%.+]] = arith.xori [[REMNEG]], [[DIVNEG]] : i1
// CHECK-DAG: [[SUM:%.+]] = arith.addf [[REM]], [[B]] : f32
// CHECK-DAG: [[ADJUSTED:%.+]] = arith.select [[DIFFER]], [[SUM]], [[REM]] : f32
// CHECK-DAG: [[SIGNEDZERO:%.+]] = math.copysign [[ZERO]], [[B]] : f32
// CHECK-DAG: [[RESULT:%.+]] = arith.select [[ISZERO]], [[SIGNEDZERO]], [[ADJUSTED]] : f32
// CHECK: krnl.store [[RESULT]],

// -----

func.func @float_fmod(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %r = "onnx.Mod"(%a, %b) {fmod = 1 : si64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// CHECK-LABEL: func.func @float_fmod(
// CHECK: [[REM:%.+]] = arith.remf [[A:%.+]], [[B:%.+]] : f32
// CHECK: [[RESULT:%.+]] = math.copysign [[REM]], [[A]] : f32
// CHECK-NOT: arith.select
// CHECK: krnl.store [[RESULT]],

// -----

func.func @signed_fmod(%a: tensor<4xi64>, %b: tensor<4xi64>) -> tensor<4xi64> {
  %r = "onnx.Mod"(%a, %b) {fmod = 1 : si64} : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
  return %r : tensor<4xi64>
}

// CHECK-LABEL: func.func @signed_fmod(
// CHECK: [[REM:%.+]] = arith.remsi [[A:%.+]], [[B:%.+]] : i64
// CHECK-NOT: arith.select
// CHECK: krnl.store [[REM]],

// -----

func.func @unsigned_mod(%a: tensor<4xui64>, %b: tensor<4xui64>) -> tensor<4xui64> {
  %r = "onnx.Mod"(%a, %b) {fmod = 0 : si64} : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xui64>
  return %r : tensor<4xui64>
}

// CHECK-LABEL: func.func @unsigned_mod(
// CHECK: [[REM:%.+]] = arith.remui [[A:%.+]], [[B:%.+]] : i64
// CHECK-NOT: arith.select
// CHECK: krnl.store [[REM]],

// -----

func.func @unsigned_fmod(%a: tensor<4xui64>, %b: tensor<4xui64>) -> tensor<4xui64> {
  %r = "onnx.Mod"(%a, %b) {fmod = 1 : si64} : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xui64>
  return %r : tensor<4xui64>
}

// CHECK-LABEL: func.func @unsigned_fmod(
// CHECK: [[REM:%.+]] = arith.remui [[A:%.+]], [[B:%.+]] : i64
// CHECK-NOT: arith.select
// CHECK: krnl.store [[REM]],
