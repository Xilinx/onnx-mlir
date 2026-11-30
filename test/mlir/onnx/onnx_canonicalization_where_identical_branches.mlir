// RUN: onnx-mlir-opt --canonicalize="test-convergence=true" %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --enable-expand-canonicalization --canonicalize="test-convergence=true" %s -split-input-file | FileCheck %s --check-prefix=TILE

// -----

func.func @same_shape(%p: tensor<2x3xi1>, %x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @same_shape(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<2x3xf32>
// CHECK-NEXT: return %[[X]] : tensor<2x3xf32>

// -----

func.func @scalar_condition(%p: tensor<i1>, %x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<i1>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @scalar_condition(
// CHECK-SAME: %[[P:[^:]+]]: tensor<i1>, %[[X:[^:]+]]: tensor<2x3xf32>
// CHECK-NEXT: return %[[X]] : tensor<2x3xf32>

// -----

func.func @broadcast_condition(%p: tensor<3xi1>, %x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<3xi1>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @broadcast_condition(
// CHECK-SAME: %[[P:[^:]+]]: tensor<3xi1>, %[[X:[^:]+]]: tensor<2x3xf32>
// CHECK-NEXT: return %[[X]] : tensor<2x3xf32>

// -----

func.func @scalar_branches(%p: tensor<i1>, %x: tensor<f32>) -> tensor<f32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
  return %r : tensor<f32>
}

// CHECK-LABEL: func.func @scalar_branches(
// CHECK-SAME: %[[P:[^:]+]]: tensor<i1>, %[[X:[^:]+]]: tensor<f32>
// CHECK-NEXT: return %[[X]] : tensor<f32>

// -----

func.func @expanded_dimension(%p: tensor<2x3xi1>, %x: tensor<1x3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<1x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @expanded_dimension(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<1x3xf32>
// CHECK-DAG: %[[SHAPE:[^ ]+]] = onnx.Constant dense<[2, 3]> : tensor<2xi64>
// CHECK-DAG: %[[R:[^ ]+]] = "onnx.Expand"(%[[X]], %[[SHAPE]])
// CHECK-NEXT: return %[[R]] : tensor<2x3xf32>

// -----

func.func @expanded_rank(%p: tensor<2x3xi1>, %x: tensor<3xf32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @expanded_rank(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<3xf32>
// CHECK-DAG: %[[SHAPE:[^ ]+]] = onnx.Constant dense<[2, 3]> : tensor<2xi64>
// CHECK-DAG: %[[R:[^ ]+]] = "onnx.Expand"(%[[X]], %[[SHAPE]])
// CHECK-NEXT: return %[[R]] : tensor<2x3xf32>

// -----

func.func @expanded_scalar(%p: tensor<2x3xi1>, %x: tensor<f32>) -> tensor<2x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<f32>, tensor<f32>) -> tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// CHECK-LABEL: func.func @expanded_scalar(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<f32>
// CHECK-DAG: %[[SHAPE:[^ ]+]] = onnx.Constant dense<[2, 3]> : tensor<2xi64>
// CHECK-DAG: %[[R:[^ ]+]] = "onnx.Expand"(%[[X]], %[[SHAPE]])
// CHECK-NEXT: return %[[R]] : tensor<2x3xf32>

// -----

func.func @dynamic_shapes(%p: tensor<?xi1>, %x: tensor<?xf32>) -> tensor<?xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<?xi1>, tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
  return %r : tensor<?xf32>
}

// CHECK-LABEL: func.func @dynamic_shapes(
// CHECK-SAME: %[[P:[^:]+]]: tensor<?xi1>, %[[X:[^:]+]]: tensor<?xf32>
// CHECK: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[X]])
// CHECK-NEXT: return %[[R]] : tensor<?xf32>

// -----

func.func @dynamic_scalar_condition(%p: tensor<i1>, %x: tensor<?xf32>) -> tensor<?xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<i1>, tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
  return %r : tensor<?xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_condition(
// CHECK-SAME: %[[P:[^:]+]]: tensor<i1>, %[[X:[^:]+]]: tensor<?xf32>
// CHECK: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[X]])
// CHECK-NEXT: return %[[R]] : tensor<?xf32>

// -----

func.func @unranked(%p: tensor<*xi1>, %x: tensor<*xf32>) -> tensor<*xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<*xi1>, tensor<*xf32>, tensor<*xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}

// CHECK-LABEL: func.func @unranked(
// CHECK-SAME: %[[P:[^:]+]]: tensor<*xi1>, %[[X:[^:]+]]: tensor<*xf32>
// CHECK: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[X]])
// CHECK-NEXT: return %[[R]] : tensor<*xf32>

// -----

func.func @different_branches(%p: tensor<2xi1>, %x: tensor<2xf32>, %y: tensor<2xf32>) -> tensor<2xf32> {
  %r = "onnx.Where"(%p, %x, %y) : (tensor<2xi1>, tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// CHECK-LABEL: func.func @different_branches(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2xi1>, %[[X:[^:]+]]: tensor<2xf32>, %[[Y:[^:]+]]: tensor<2xf32>
// CHECK: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[Y]])
// CHECK-NEXT: return %[[R]] : tensor<2xf32>

// -----

func.func @expanded_multiple_dimensions(%p: tensor<2x4x3xi1>, %x: tensor<1x4x1xf32>) -> tensor<2x4x3xf32> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x4x3xi1>, tensor<1x4x1xf32>, tensor<1x4x1xf32>) -> tensor<2x4x3xf32>
  return %r : tensor<2x4x3xf32>
}

// CHECK-LABEL: func.func @expanded_multiple_dimensions(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x4x3xi1>, %[[X:[^:]+]]: tensor<1x4x1xf32>
// CHECK-DAG: %[[SHAPE:[^ ]+]] = onnx.Constant dense<[2, 4, 3]> : tensor<3xi64>
// CHECK-DAG: %[[R:[^ ]+]] = "onnx.Expand"(%[[X]], %[[SHAPE]])
// CHECK-NEXT: return %[[R]] : tensor<2x4x3xf32>

// TILE-LABEL: func.func @expanded_multiple_dimensions(
// TILE-SAME: %[[P:[^:]+]]: tensor<2x4x3xi1>, %[[X:[^:]+]]: tensor<1x4x1xf32>
// TILE-DAG: %[[REPEATS:[^ ]+]] = onnx.Constant dense<[2, 1, 3]> : tensor<3xi64>
// TILE-DAG: %[[R:[^ ]+]] = "onnx.Tile"(%[[X]], %[[REPEATS]])
// TILE-NEXT: return %[[R]] : tensor<2x4x3xf32>

// -----

func.func @quantized_same_shape(%p: tensor<2x3xi1>, %x: tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>, tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
  return %r : tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
}

// CHECK-LABEL: func.func @quantized_same_shape(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<2x3x!quant.uniform<i8:f32, {{[^>]+}}>>
// CHECK-NEXT: return %[[X]] : tensor<2x3x!quant.uniform<i8:f32, {{[^>]+}}>>

// -----

func.func @quantized_expanded_dimension(%p: tensor<2x3xi1>, %x: tensor<1x3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<1x3x!quant.uniform<i8:f32, 0.5:3>>, tensor<1x3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
  return %r : tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
}

// CHECK-LABEL: func.func @quantized_expanded_dimension(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<1x3x!quant.uniform<i8:f32, {{[^>]+}}>>
// CHECK-NEXT: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[X]])
// CHECK-NEXT: return %[[R]] : tensor<2x3x!quant.uniform<i8:f32, {{[^>]+}}>>

// -----

func.func @quantized_expanded_rank(%p: tensor<2x3xi1>, %x: tensor<3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>> {
  %r = "onnx.Where"(%p, %x, %x) : (tensor<2x3xi1>, tensor<3x!quant.uniform<i8:f32, 0.5:3>>, tensor<3x!quant.uniform<i8:f32, 0.5:3>>) -> tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
  return %r : tensor<2x3x!quant.uniform<i8:f32, 0.5:3>>
}

// CHECK-LABEL: func.func @quantized_expanded_rank(
// CHECK-SAME: %[[P:[^:]+]]: tensor<2x3xi1>, %[[X:[^:]+]]: tensor<3x!quant.uniform<i8:f32, {{[^>]+}}>>
// CHECK-NEXT: %[[R:[^ ]+]] = "onnx.Where"(%[[P]], %[[X]], %[[X]])
// CHECK-NEXT: return %[[R]] : tensor<2x3x!quant.uniform<i8:f32, {{[^>]+}}>>
