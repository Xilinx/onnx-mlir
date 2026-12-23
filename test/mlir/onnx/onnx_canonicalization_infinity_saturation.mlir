// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s --check-prefix=STRICT
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=true --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s

func.func @saturation_through_widening(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %wide = "onnx.Cast"(%x) {to = f64, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf64>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %wide2 = "onnx.Cast"(%first) {to = f64, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf64>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @saturation_through_widening(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-DAG: [[LO:%[a-zA-Z0-9_]+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG: [[HI:%[a-zA-Z0-9_]+]] = onnx.Constant dense<3.40282347E+38> : tensor<f32>
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]], [[LO]], [[HI]])
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// STRICT-LABEL: func.func @saturation_through_widening(
// STRICT-NOT: "onnx.Clip"
// STRICT: return

// -----

func.func @commuted_predicates(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%pos, %inf) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%neg, %inf2) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @commuted_predicates(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-DAG: [[LO:%[a-zA-Z0-9_]+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG: [[HI:%[a-zA-Z0-9_]+]] = onnx.Constant dense<3.40282347E+38> : tensor<f32>
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]], [[LO]], [[HI]])
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @direct_input(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @direct_input(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-NOT: "onnx.IsInf"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]],
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @wrong_extremum(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.0> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.0> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @wrong_extremum(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @disabled_inf_detection(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 0 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 0 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @disabled_inf_detection(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @wrong_sign(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Greater"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @wrong_sign(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @wrong_selection(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %first, %lo) : (tensor<2x3xi1>, tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @wrong_selection(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @wrong_threshold(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %hi) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @wrong_threshold(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @narrow_classification(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %wide = "onnx.Cast"(%x) {to = f16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf16>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %wide2 = "onnx.Cast"(%first) {to = f16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xf16>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @narrow_classification(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @live_intermediate(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out, %first : tensor<2x3xf32>, tensor<2x3xf32>
}

// CHECK-LABEL: func.func @live_intermediate(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-DAG: [[LO:%[a-zA-Z0-9_]+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG: [[HI:%[a-zA-Z0-9_]+]] = onnx.Constant dense<3.40282347E+38> : tensor<f32>
// CHECK: [[FIRST:%[a-zA-Z0-9_]+]] = "onnx.Where"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]], [[LO]], [[HI]])
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]], [[FIRST]]

// STRICT-LABEL: func.func @live_intermediate(
// STRICT-NOT: "onnx.Clip"
// STRICT: return

// -----

func.func @dynamic_shape(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<?x3xf32>) -> tensor<?x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<?x3xf32>, tensor<1xf32>) -> tensor<?x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<?x3xi1>, tensor<?x3xi1>) -> tensor<?x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<?x3xi1>, tensor<1xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<?x3xf32>) -> tensor<?x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<?x3xf32>, tensor<1xf32>) -> tensor<?x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<?x3xi1>, tensor<?x3xi1>) -> tensor<?x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<?x3xi1>, tensor<1xf32>, tensor<?x3xf32>) -> tensor<?x3xf32>
  return %out : tensor<?x3xf32>
}

// CHECK-LABEL: func.func @dynamic_shape(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-DAG: [[LO:%[a-zA-Z0-9_]+]] = onnx.Constant dense<-3.40282347E+38> : tensor<f32>
// CHECK-DAG: [[HI:%[a-zA-Z0-9_]+]] = onnx.Constant dense<3.40282347E+38> : tensor<f32>
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]], [[LO]], [[HI]])
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @nonsplat_bound(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<[[3.40282347E+38], [3.0]]> : tensor<2x1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<2x1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @nonsplat_bound(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @quantization_boundary(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %scale = onnx.Constant dense<0.5> : tensor<f32>
  %zp = onnx.Constant dense<0> : tensor<i8>
  %q = "onnx.QuantizeLinear"(%first, %scale, %zp) : (tensor<2x3xf32>, tensor<f32>, tensor<i8>) -> tensor<2x3xi8>
  %dq = "onnx.DequantizeLinear"(%q, %scale, %zp) : (tensor<2x3xi8>, tensor<f32>, tensor<i8>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%dq) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%dq, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %dq) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @quantization_boundary(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.QuantizeLinear"
// CHECK: "onnx.DequantizeLinear"
// CHECK-NOT: "onnx.Clip"
// CHECK: return

// -----

func.func @half_to_float(%x: tensor<2x3xf16>) -> tensor<2x3xf16> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf16>
  %hi = onnx.Constant dense<65504.0> : tensor<1xf16>
  %lo = onnx.Constant dense<-65504.0> : tensor<1xf16>
  %wide = "onnx.Cast"(%x) {to = f32, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf32>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf16>, tensor<1xf16>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  %wide2 = "onnx.Cast"(%first) {to = f32, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf16>, tensor<1xf16>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  return %out : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @half_to_float(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-NOT: "onnx.IsInf"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]],
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @bfloat_to_float(%x: tensor<2x3xbf16>) -> tensor<2x3xbf16> {
  %zero = onnx.Constant dense<0.0> : tensor<1xbf16>
  %hi = onnx.Constant dense<3.38953139E+38> : tensor<1xbf16>
  %lo = onnx.Constant dense<-3.38953139E+38> : tensor<1xbf16>
  %wide = "onnx.Cast"(%x) {to = f32, saturate = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xf32>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xbf16>, tensor<1xbf16>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
  %wide2 = "onnx.Cast"(%first) {to = f32, saturate = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xf32>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xbf16>, tensor<1xbf16>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xbf16>, tensor<2x3xbf16>) -> tensor<2x3xbf16>
  return %out : tensor<2x3xbf16>
}

// CHECK-LABEL: func.func @bfloat_to_float(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-NOT: "onnx.IsInf"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]],
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @half_to_double(%x: tensor<2x3xf16>) -> tensor<2x3xf16> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf16>
  %hi = onnx.Constant dense<65504.0> : tensor<1xf16>
  %lo = onnx.Constant dense<-65504.0> : tensor<1xf16>
  %wide = "onnx.Cast"(%x) {to = f64, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf64>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf16>, tensor<1xf16>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  %wide2 = "onnx.Cast"(%first) {to = f64, saturate = 1 : si64} : (tensor<2x3xf16>) -> tensor<2x3xf64>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf16>, tensor<1xf16>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
  return %out : tensor<2x3xf16>
}

// CHECK-LABEL: func.func @half_to_double(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-NOT: "onnx.IsInf"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]],
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @direct_double(%x: tensor<2x3xf64>) -> tensor<2x3xf64> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf64>
  %hi = onnx.Constant dense<1.7976931348623157E+308> : tensor<1xf64>
  %lo = onnx.Constant dense<-1.7976931348623157E+308> : tensor<1xf64>
  %inf = "onnx.IsInf"(%x) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf64>, tensor<1xf64>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf64>, tensor<2x3xf64>) -> tensor<2x3xf64>
  %inf2 = "onnx.IsInf"(%first) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xf64>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf64>, tensor<1xf64>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf64>, tensor<2x3xf64>) -> tensor<2x3xf64>
  return %out : tensor<2x3xf64>
}

// CHECK-LABEL: func.func @direct_double(
// CHECK-SAME: [[INPUT:%[a-zA-Z0-9_]+]]:
// CHECK-NOT: "onnx.IsInf"
// CHECK: [[CLIP:%[a-zA-Z0-9_]+]] = "onnx.Clip"([[INPUT]],
// CHECK-NOT: "onnx.Clip"
// CHECK: return [[CLIP]]

// -----

func.func @reduced_precision_classification(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %zero = onnx.Constant dense<0.0> : tensor<1xf32>
  %hi = onnx.Constant dense<3.40282347E+38> : tensor<1xf32>
  %lo = onnx.Constant dense<-3.40282347E+38> : tensor<1xf32>
  %wide = "onnx.Cast"(%x) {to = bf16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xbf16>
  %inf = "onnx.IsInf"(%wide) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xi1>
  %pos = "onnx.Greater"(%x, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %p = "onnx.And"(%inf, %pos) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %first = "onnx.Where"(%p, %hi, %x) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %wide2 = "onnx.Cast"(%first) {to = bf16, saturate = 1 : si64} : (tensor<2x3xf32>) -> tensor<2x3xbf16>
  %inf2 = "onnx.IsInf"(%wide2) {detect_negative = 1 : si64, detect_positive = 1 : si64} : (tensor<2x3xbf16>) -> tensor<2x3xi1>
  %neg = "onnx.Less"(%first, %zero) : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xi1>
  %n = "onnx.And"(%inf2, %neg) : (tensor<2x3xi1>, tensor<2x3xi1>) -> tensor<2x3xi1>
  %out = "onnx.Where"(%n, %lo, %first) : (tensor<2x3xi1>, tensor<1xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %out : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @reduced_precision_classification(
// CHECK-NOT: "onnx.Clip"
// CHECK: "onnx.IsInf"
// CHECK-NOT: "onnx.Clip"
// CHECK: return
