// SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its affiliates

// RUN: onnx-mlir-opt --shape-inference %s -split-input-file | FileCheck %s --enable-var-scope

func.func @gather_elements_ui16(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> {
  %indices = "onnx.Constant"() {value = dense<[[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1]]> : tensor<3x4xui16>} : () -> tensor<3x4xui16>
  %0 = "onnx.GatherElements"(%arg0, %indices) {axis = 1 : si64} : (tensor<3x4xf32>, tensor<3x4xui16>) -> tensor<3x4xf32>
  "onnx.Return"(%0) : (tensor<3x4xf32>) -> ()
// CHECK-LABEL: func.func @gather_elements_ui16
// CHECK: "onnx.GatherElements"({{.*}}) {axis = 1 : si64} : (tensor<3x4xf32>, tensor<3x4xui16>) -> tensor<3x4xf32>
}

// -----

func.func @gather_elements_ui32(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %indices = "onnx.Constant"() {value = dense<[[0, 1, 2], [2, 1, 0]]> : tensor<2x3xui32>} : () -> tensor<2x3xui32>
  %0 = "onnx.GatherElements"(%arg0, %indices) {axis = 1 : si64} : (tensor<2x3xf32>, tensor<2x3xui32>) -> tensor<2x3xf32>
  "onnx.Return"(%0) : (tensor<2x3xf32>) -> ()
// CHECK-LABEL: func.func @gather_elements_ui32
// CHECK: "onnx.GatherElements"({{.*}}) {axis = 1 : si64} : (tensor<2x3xf32>, tensor<2x3xui32>) -> tensor<2x3xf32>
}

// -----

func.func @gather_nd_ui16(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xui16>) -> tensor<2xf32> {
  %0 = "onnx.GatherND"(%arg0, %arg1) {batch_dims = 0 : si64} : (tensor<2x2xf32>, tensor<2x2xui16>) -> tensor<2xf32>
  "onnx.Return"(%0) : (tensor<2xf32>) -> ()
// CHECK-LABEL: func.func @gather_nd_ui16
// CHECK: "onnx.GatherND"({{.*}}) {batch_dims = 0 : si64} : (tensor<2x2xf32>, tensor<2x2xui16>) -> tensor<2xf32>
}

// -----

func.func @gather_ui16(%arg0: tensor<3x2xf32>, %arg1: tensor<2x2xui16>) -> tensor<2x2x2xf32> {
  %0 = "onnx.Gather"(%arg0, %arg1) {axis = 0 : si64} : (tensor<3x2xf32>, tensor<2x2xui16>) -> tensor<2x2x2xf32>
  "onnx.Return"(%0) : (tensor<2x2x2xf32>) -> ()
// CHECK-LABEL: func.func @gather_ui16
// CHECK: "onnx.Gather"({{.*}}) {axis = 0 : si64} : (tensor<3x2xf32>, tensor<2x2xui16>) -> tensor<2x2x2xf32>
}

// -----

func.func @scatter_elements_ui16(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> tensor<3xf32> {
  %indices = "onnx.Constant"() {value = dense<[0, 2, 1]> : tensor<3xui16>} : () -> tensor<3xui16>
  %0 = "onnx.ScatterElements"(%arg0, %indices, %arg1) {axis = 0 : si64, reduction = "none"} : (tensor<3xf32>, tensor<3xui16>, tensor<3xf32>) -> tensor<3xf32>
  "onnx.Return"(%0) : (tensor<3xf32>) -> ()
// CHECK-LABEL: func.func @scatter_elements_ui16
// CHECK: "onnx.ScatterElements"({{.*}}) {axis = 0 : si64, reduction = "none"} : (tensor<3xf32>, tensor<3xui16>, tensor<3xf32>) -> tensor<3xf32>
}

// -----

func.func @scatter_nd_ui16(%arg0: tensor<4x4xf32>, %arg1: tensor<2xf32>) -> tensor<4x4xf32> {
  %indices = "onnx.Constant"() {value = dense<[[0, 0], [1, 1]]> : tensor<2x2xui16>} : () -> tensor<2x2xui16>
  %0 = "onnx.ScatterND"(%arg0, %indices, %arg1) {reduction = "none"} : (tensor<4x4xf32>, tensor<2x2xui16>, tensor<2xf32>) -> tensor<4x4xf32>
  "onnx.Return"(%0) : (tensor<4x4xf32>) -> ()
// CHECK-LABEL: func.func @scatter_nd_ui16
// CHECK: "onnx.ScatterND"({{.*}}) {reduction = "none"} : (tensor<4x4xf32>, tensor<2x2xui16>, tensor<2xf32>) -> tensor<4x4xf32>
}

// -----

func.func @scatter_nd_ui32(%arg0: tensor<2x3xf32>, %arg1: tensor<2xf32>) -> tensor<2x3xf32> {
  %indices = "onnx.Constant"() {value = dense<[[0, 1], [1, 2]]> : tensor<2x2xui32>} : () -> tensor<2x2xui32>
  %0 = "onnx.ScatterND"(%arg0, %indices, %arg1) {reduction = "none"} : (tensor<2x3xf32>, tensor<2x2xui32>, tensor<2xf32>) -> tensor<2x3xf32>
  "onnx.Return"(%0) : (tensor<2x3xf32>) -> ()
// CHECK-LABEL: func.func @scatter_nd_ui32
// CHECK: "onnx.ScatterND"({{.*}}) {reduction = "none"} : (tensor<2x3xf32>, tensor<2x2xui32>, tensor<2xf32>) -> tensor<2x3xf32>
}

// -----

// GatherElements inherits ui16 indices from TopK; no ui16 literal on the GatherElements op.
func.func @gather_elements_from_topk_ui16(%arg0: tensor<3x4xf32>) -> tensor<*xf32> {
  %k = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %values, %indices = "onnx.TopK"(%arg0, %k) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xf32>, tensor<1xi64>) -> (tensor<*xf32>, tensor<*xui16>)
  %0 = "onnx.GatherElements"(%arg0, %indices) {axis = 1 : si64} : (tensor<3x4xf32>, tensor<*xui16>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
// CHECK-LABEL: func.func @gather_elements_from_topk_ui16
// CHECK-DAG: "onnx.TopK"({{.*}}) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xf32>, tensor<1xi64>) -> (tensor<3x2xf32>, tensor<3x2xui16>)
// CHECK: "onnx.GatherElements"({{.*}}) {axis = 1 : si64} : (tensor<3x4xf32>, tensor<3x2xui16>) -> tensor<3x2xf32>
}

// -----

// Gather: ranked ui16 indices argument, unranked result type on the op.
func.func @gather_ui16_unranked(%arg0: tensor<3x2xf32>, %arg1: tensor<2x2xui16>) -> tensor<*xf32> {
  %0 = "onnx.Gather"(%arg0, %arg1) {axis = 0 : si64} : (tensor<3x2xf32>, tensor<2x2xui16>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
// CHECK-LABEL: func.func @gather_ui16_unranked
// CHECK: "onnx.Gather"({{.*}}) {axis = 0 : si64} : (tensor<3x2xf32>, tensor<2x2xui16>) -> tensor<2x2x2xf32>
}

// -----

// ScatterElements inherits ui16 indices from TopK.
func.func @scatter_elements_from_topk_ui16(%arg0: tensor<3x4xf32>, %updates: tensor<3x2xf32>) -> tensor<*xf32> {
  %k = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %values, %indices = "onnx.TopK"(%arg0, %k) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xf32>, tensor<1xi64>) -> (tensor<*xf32>, tensor<*xui16>)
  %0 = "onnx.ScatterElements"(%arg0, %indices, %updates) {axis = 1 : si64, reduction = "none"} : (tensor<3x4xf32>, tensor<*xui16>, tensor<3x2xf32>) -> tensor<*xf32>
  "onnx.Return"(%0) : (tensor<*xf32>) -> ()
// CHECK-LABEL: func.func @scatter_elements_from_topk_ui16
// CHECK-DAG: "onnx.TopK"({{.*}}) {axis = 1 : si64, largest = 1 : si64, sorted = 1 : si64} : (tensor<3x4xf32>, tensor<1xi64>) -> (tensor<3x2xf32>, tensor<3x2xui16>)
// CHECK: "onnx.ScatterElements"({{.*}}) {axis = 1 : si64, reduction = "none"} : (tensor<3x4xf32>, tensor<3x2xui16>, tensor<3x2xf32>) -> tensor<3x4xf32>
}

// -----

// Verify each index width directly and infer results from runtime index shapes.
// The i64 case preserves the standard ONNX index type.

func.func @indices_i8(%data: tensor<4xf32>, %indices: tensor<2xi8>, %coordinates: tensor<2x1xi8>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi8>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi8>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi8>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_i8(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xi8>, %[[COORDINATES:.*]]: tensor<2x1xi8>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi8>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_ui8(%data: tensor<4xf32>, %indices: tensor<2xui8>, %coordinates: tensor<2x1xui8>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui8>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui8>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui8>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_ui8(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xui8>, %[[COORDINATES:.*]]: tensor<2x1xui8>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui8>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui8>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_i16(%data: tensor<4xf32>, %indices: tensor<2xi16>, %coordinates: tensor<2x1xi16>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi16>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi16>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi16>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_i16(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xi16>, %[[COORDINATES:.*]]: tensor<2x1xi16>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi16>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_ui16(%data: tensor<4xf32>, %indices: tensor<2xui16>, %coordinates: tensor<2x1xui16>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui16>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui16>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui16>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_ui16(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xui16>, %[[COORDINATES:.*]]: tensor<2x1xui16>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui16>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui16>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_i32(%data: tensor<4xf32>, %indices: tensor<2xi32>, %coordinates: tensor<2x1xi32>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi32>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi32>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_i32(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xi32>, %[[COORDINATES:.*]]: tensor<2x1xi32>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_ui32(%data: tensor<4xf32>, %indices: tensor<2xui32>, %coordinates: tensor<2x1xui32>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui32>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui32>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui32>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_ui32(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xui32>, %[[COORDINATES:.*]]: tensor<2x1xui32>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xui32>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xui32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xui32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xui32>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>

// -----

func.func @indices_i64(%data: tensor<4xf32>, %indices: tensor<2xi64>, %coordinates: tensor<2x1xi64>, %updates: tensor<2xf32>) -> (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) {
  %gather = "onnx.Gather"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<*xf32>
  %gather_nd = "onnx.GatherND"(%data, %coordinates) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi64>) -> tensor<*xf32>
  %gather_elements = "onnx.GatherElements"(%data, %indices) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<*xf32>
  %scatter = "onnx.Scatter"(%data, %indices, %updates) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_nd = "onnx.ScatterND"(%data, %coordinates, %updates) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi64>, tensor<2xf32>) -> tensor<*xf32>
  %scatter_elements = "onnx.ScatterElements"(%data, %indices, %updates) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi64>, tensor<2xf32>) -> tensor<*xf32>
  "onnx.Return"(%gather, %gather_nd, %gather_elements, %scatter, %scatter_nd, %scatter_elements) : (tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>, tensor<*xf32>) -> ()
}

// CHECK-LABEL: func.func @indices_i64(
// CHECK-SAME: %[[DATA:.*]]: tensor<4xf32>, %[[INDICES:.*]]: tensor<2xi64>, %[[COORDINATES:.*]]: tensor<2x1xi64>, %[[UPDATES:.*]]: tensor<2xf32>
// CHECK-DAG: %[[GATHER:.*]] = "onnx.Gather"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ND:.*]] = "onnx.GatherND"(%[[DATA]], %[[COORDINATES]]) {batch_dims = 0 : si64} : (tensor<4xf32>, tensor<2x1xi64>) -> tensor<2xf32>
// CHECK-DAG: %[[GATHER_ELEMENTS:.*]] = "onnx.GatherElements"(%[[DATA]], %[[INDICES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>) -> tensor<2xf32>
// CHECK-DAG: %[[SCATTER:.*]] = "onnx.Scatter"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64} : (tensor<4xf32>, tensor<2xi64>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ND:.*]] = "onnx.ScatterND"(%[[DATA]], %[[COORDINATES]], %[[UPDATES]]) {reduction = "none"} : (tensor<4xf32>, tensor<2x1xi64>, tensor<2xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[SCATTER_ELEMENTS:.*]] = "onnx.ScatterElements"(%[[DATA]], %[[INDICES]], %[[UPDATES]]) {axis = 0 : si64, reduction = "none"} : (tensor<4xf32>, tensor<2xi64>, tensor<2xf32>) -> tensor<4xf32>
// CHECK: onnx.Return %[[GATHER]], %[[GATHER_ND]], %[[GATHER_ELEMENTS]], %[[SCATTER]], %[[SCATTER_ND]], %[[SCATTER_ELEMENTS]] : tensor<2xf32>, tensor<2xf32>, tensor<2xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
