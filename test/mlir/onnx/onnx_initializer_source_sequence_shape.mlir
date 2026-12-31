// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates

// RUN: %python -c "import struct, sys; open(sys.argv[1], 'wb').write(struct.pack('<q', 2))" %t.shape
// RUN: sed 's|SHAPE_FILE|%t.shape|g' %s | onnx-mlir-opt --onnx-materialize-initializer-sources="skip-all" | FileCheck %s

// An unrolled sequence supplies the shape. The tensor being reshaped stays deferred.
func.func @sequence_shape() -> tensor<2x2xf32> {
  %shape = "onnx.InitializerSource"() {kind = "external_data", length = 8 : i64, name = "extent", offset = 0 : i64, path = "SHAPE_FILE", scope = []} : () -> tensor<1xi64>
  %weights = "onnx.InitializerSource"() {kind = "external_data", length = 16 : i64, name = "weights", offset = 0 : i64, path = "/not/read", scope = []} : () -> tensor<4xf32>
  %sequence = "onnx.SequenceEmpty"() {dtype = 7 : si64} : () -> !onnx.Seq<tensor<*xi64>>
  %none = "onnx.NoValue"() {value} : () -> none
  %first = "onnx.SequenceInsert"(%sequence, %shape, %none) : (!onnx.Seq<tensor<*xi64>>, tensor<1xi64>, none) -> !onnx.Seq<tensor<*xi64>>
  %second = "onnx.SequenceInsert"(%first, %shape, %none) : (!onnx.Seq<tensor<*xi64>>, tensor<1xi64>, none) -> !onnx.Seq<tensor<*xi64>>
  %dimensions = "onnx.ConcatFromSequence"(%second) {axis = 0 : si64} : (!onnx.Seq<tensor<*xi64>>) -> tensor<2xi64>
  %result = "onnx.Reshape"(%weights, %dimensions) {allowzero = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xf32>
  return %result : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @sequence_shape
// CHECK-DAG: %[[EXTENT:[a-zA-Z0-9_]+]] = onnx.Constant dense<2> : tensor<1xi64>
// CHECK-DAG: %[[WEIGHTS:[a-zA-Z0-9_]+]] = "onnx.InitializerSource"() {{.*}}name = "weights"
// CHECK: "onnx.SequenceInsert"({{.*}}, %[[EXTENT]],
// CHECK: "onnx.Reshape"(%[[WEIGHTS]],
