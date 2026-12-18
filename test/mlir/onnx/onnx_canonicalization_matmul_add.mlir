// Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=true --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s --check-prefixes=CHECK,FUSE
// RUN: onnx-mlir-opt --unsafe-fp-math-optimizations=false --canonicalize="test-convergence=true" %s --split-input-file | FileCheck %s --check-prefixes=CHECK,STRICT

func.func @matrix(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>, %c: tensor<3x7xf32>, %d: tensor<7x5xf32>) -> tensor<3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<3x7xf32>, tensor<7x5xf32>) -> tensor<3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
  return %sum : tensor<3x5xf32>
}

// CHECK-LABEL: func.func @matrix(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[C:[^:]+]]: {{.*}}, %[[D:[^:]+]]:
// FUSE-DAG: [[L:%[^ ]+]] = "onnx.Concat"(%[[A]], %[[C]]) {{.*}}axis = 1 : si64{{.*}} -> tensor<3x11xf32>
// FUSE-DAG: [[R:%[^ ]+]] = "onnx.Concat"(%[[B]], %[[D]]) {{.*}}axis = 0 : si64{{.*}} -> tensor<11x5xf32>
// FUSE: [[SUM:%[^ ]+]] = "onnx.MatMul"([[L]], [[R]])
// FUSE-NOT: "onnx.
// FUSE: return [[SUM]]
// STRICT: [[CD:%[^ ]+]] = "onnx.MatMul"(%[[C]], %[[D]])
// STRICT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%[[A]], %[[B]], [[CD]])
// STRICT: return [[SUM]]

// -----

func.func @batch(%a: tensor<2x3x4xf32>, %b: tensor<2x4x5xf32>, %c: tensor<2x3x7xf32>, %d: tensor<2x7x5xf32>) -> tensor<2x3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<2x3x7xf32>, tensor<2x7x5xf32>) -> tensor<2x3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  return %sum : tensor<2x3x5xf32>
}

// CHECK-LABEL: func.func @batch(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[C:[^:]+]]: {{.*}}, %[[D:[^:]+]]:
// FUSE-DAG: [[L:%[^ ]+]] = "onnx.Concat"(%[[A]], %[[C]]) {{.*}}axis = 2 : si64{{.*}} -> tensor<2x3x11xf32>
// FUSE-DAG: [[R:%[^ ]+]] = "onnx.Concat"(%[[B]], %[[D]]) {{.*}}axis = 1 : si64{{.*}} -> tensor<2x11x5xf32>
// FUSE: [[SUM:%[^ ]+]] = "onnx.MatMul"([[L]], [[R]])
// FUSE-NOT: "onnx.
// FUSE: return [[SUM]]
// STRICT-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(
// STRICT-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(
// STRICT: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// STRICT: return [[SUM]]

// -----

func.func @broadcast_add(%a: tensor<1x4xf32>, %b: tensor<4x5xf32>, %c: tensor<3x7xf32>, %d: tensor<7x5xf32>) -> tensor<3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<1x4xf32>, tensor<4x5xf32>) -> tensor<1x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<3x7xf32>, tensor<7x5xf32>) -> tensor<3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<1x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
  return %sum : tensor<3x5xf32>
}

// CHECK-LABEL: func.func @broadcast_add(
// CHECK-NOT: "onnx.Concat"
// CHECK: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK-NEXT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%{{[^,]+}}, %{{[^,]+}}, [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @broadcast_batch(%a: tensor<1x3x4xf32>, %b: tensor<2x4x5xf32>, %c: tensor<2x3x7xf32>, %d: tensor<2x7x5xf32>) -> tensor<2x3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<1x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<2x3x7xf32>, tensor<2x7x5xf32>) -> tensor<2x3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  return %sum : tensor<2x3x5xf32>
}

// CHECK-LABEL: func.func @broadcast_batch(
// CHECK-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(
// CHECK-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// CHECK: return [[SUM]]

// -----

func.func @dynamic(%a: tensor<?x4xf32>, %b: tensor<4x5xf32>, %c: tensor<?x7xf32>, %d: tensor<7x5xf32>) -> tensor<?x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<?x4xf32>, tensor<4x5xf32>) -> tensor<?x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<?x7xf32>, tensor<7x5xf32>) -> tensor<?x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<?x5xf32>, tensor<?x5xf32>) -> tensor<?x5xf32>
  return %sum : tensor<?x5xf32>
}

// CHECK-LABEL: func.func @dynamic(
// CHECK-NOT: "onnx.Concat"
// CHECK: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK-NEXT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%{{[^,]+}}, %{{[^,]+}}, [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @shared_result(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>, %c: tensor<3x7xf32>, %d: tensor<7x5xf32>) -> (tensor<3x5xf32>, tensor<3x5xf32>) {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<3x7xf32>, tensor<7x5xf32>) -> tensor<3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
  return %sum, %ab : tensor<3x5xf32>, tensor<3x5xf32>
}

// CHECK-LABEL: func.func @shared_result(
// CHECK-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(
// CHECK-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// CHECK: return [[SUM]], [[AB]]

// -----

func.func @vector(%a: tensor<4xf32>, %b: tensor<4x5xf32>, %c: tensor<7xf32>, %d: tensor<7x5xf32>) -> tensor<5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<4xf32>, tensor<4x5xf32>) -> tensor<5xf32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<7xf32>, tensor<7x5xf32>) -> tensor<5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<5xf32>, tensor<5xf32>) -> tensor<5xf32>
  return %sum : tensor<5xf32>
}

// CHECK-LABEL: func.func @vector(
// CHECK-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(
// CHECK-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// CHECK: return [[SUM]]

// -----

func.func @integer(%a: tensor<3x4xi32>, %b: tensor<4x5xi32>, %c: tensor<3x7xi32>, %d: tensor<7x5xi32>) -> tensor<3x5xi32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<3x4xi32>, tensor<4x5xi32>) -> tensor<3x5xi32>
  %cd = "onnx.MatMul"(%c, %d) : (tensor<3x7xi32>, tensor<7x5xi32>) -> tensor<3x5xi32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<3x5xi32>, tensor<3x5xi32>) -> tensor<3x5xi32>
  return %sum : tensor<3x5xi32>
}

// CHECK-LABEL: func.func @integer(
// CHECK-NOT: "onnx.Concat"
// CHECK: [[CD:%[^ ]+]] = "onnx.MatMul"(
// CHECK-NEXT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%{{[^,]+}}, %{{[^,]+}}, [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @shared_lhs(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>, %d: tensor<4x5xf32>) -> tensor<3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %cd = "onnx.MatMul"(%a, %d) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
  return %sum : tensor<3x5xf32>
}

// CHECK-LABEL: func.func @shared_lhs(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[OTHER:[^:]+]]:
// CHECK-NOT: "onnx.Concat"
// CHECK: [[CD:%[^ ]+]] = "onnx.MatMul"(%[[A]], %[[OTHER]])
// CHECK-NEXT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%[[A]], %[[B]], [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @shared_rhs(%a: tensor<3x4xf32>, %b: tensor<4x5xf32>, %c: tensor<3x4xf32>) -> tensor<3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %cd = "onnx.MatMul"(%c, %b) : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
  return %sum : tensor<3x5xf32>
}

// CHECK-LABEL: func.func @shared_rhs(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[OTHER:[^:]+]]:
// CHECK-NOT: "onnx.Concat"
// CHECK: [[CD:%[^ ]+]] = "onnx.MatMul"(%[[OTHER]], %[[B]])
// CHECK-NEXT: [[SUM:%[^ ]+]] = "onnx.Gemm"(%[[A]], %[[B]], [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @shared_lhs_batch(%a: tensor<2x3x4xf32>, %b: tensor<2x4x5xf32>, %d: tensor<2x4x5xf32>) -> tensor<2x3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %cd = "onnx.MatMul"(%a, %d) : (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  return %sum : tensor<2x3x5xf32>
}

// CHECK-LABEL: func.func @shared_lhs_batch(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[OTHER:[^:]+]]:
// CHECK-NOT: "onnx.Concat"
// CHECK-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(%[[A]], %[[B]])
// CHECK-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(%[[A]], %[[OTHER]])
// CHECK-NOT: "onnx.Concat"
// CHECK: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]

// -----

func.func @shared_rhs_batch(%a: tensor<2x3x4xf32>, %b: tensor<2x4x5xf32>, %c: tensor<2x3x4xf32>) -> tensor<2x3x5xf32> {
  %ab = "onnx.MatMul"(%a, %b) : (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %cd = "onnx.MatMul"(%c, %b) : (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>
  %sum = "onnx.Add"(%ab, %cd) : (tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
  return %sum : tensor<2x3x5xf32>
}

// CHECK-LABEL: func.func @shared_rhs_batch(
// CHECK-SAME: %[[A:[^:]+]]: {{.*}}, %[[B:[^:]+]]: {{.*}}, %[[OTHER:[^:]+]]:
// CHECK-NOT: "onnx.Concat"
// CHECK-DAG: [[AB:%[^ ]+]] = "onnx.MatMul"(%[[A]], %[[B]])
// CHECK-DAG: [[CD:%[^ ]+]] = "onnx.MatMul"(%[[OTHER]], %[[B]])
// CHECK-NOT: "onnx.Concat"
// CHECK: [[SUM:%[^ ]+]] = "onnx.Add"([[AB]], [[CD]])
// CHECK-NOT: "onnx.Concat"
// CHECK: return [[SUM]]
