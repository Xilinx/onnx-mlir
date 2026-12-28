// RUN: onnx-mlir-opt --decompose-onnx %s | FileCheck %s --check-prefix=DEFAULT
// RUN: onnx-mlir-opt --decompose-onnx='enable-spacetodepth-decompose' %s | FileCheck %s
// RUN: onnx-mlir-opt --onnx-hybrid-transform='shape-inference=false canonicalization=false constant-propagation=false recomposition=false enable-spacetodepth-decompose' %s | FileCheck %s

func.func @implicit_dcr(%arg0: tensor<1x2x4x6xf32>) -> tensor<1x8x2x3xf32> {
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64} : (tensor<1x2x4x6xf32>) -> tensor<1x8x2x3xf32>
  return %0 : tensor<1x8x2x3xf32>
}

// DEFAULT-LABEL: func.func @implicit_dcr(
// DEFAULT-NEXT: %[[NATIVE:[^ ]+]] = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64, mode = "DCR"} : (tensor<1x2x4x6xf32>) -> tensor<1x8x2x3xf32>
// DEFAULT-NEXT: return %[[NATIVE]] : tensor<1x8x2x3xf32>
// DEFAULT-NEXT: }

// CHECK-LABEL: func.func @implicit_dcr(
// CHECK-SAME: %[[INPUT:[^:]+]]: tensor<1x2x4x6xf32>) -> tensor<1x8x2x3xf32> {
// CHECK-DAG: %[[SPLIT_SHAPE:[^ ]+]] = onnx.Constant dense<[1, 2, 2, 2, 3, 2]> : tensor<6xi64>
// CHECK-DAG: %[[OUT_SHAPE:[^ ]+]] = onnx.Constant dense<[1, 8, 2, 3]> : tensor<4xi64>
// CHECK: %[[SPLIT:[^ ]+]] = "onnx.Reshape"(%[[INPUT]], %[[SPLIT_SHAPE]]) {allowzero = 0 : si64}
// CHECK-SAME: : (tensor<1x2x4x6xf32>, tensor<6xi64>) -> tensor<1x2x2x2x3x2xf32>
// CHECK-NEXT: %[[TRANSPOSE:[^ ]+]] = "onnx.Transpose"(%[[SPLIT]]) {perm = [0, 3, 5, 1, 2, 4]}
// CHECK-SAME: : (tensor<1x2x2x2x3x2xf32>) -> tensor<1x2x2x2x2x3xf32>
// CHECK-NEXT: %[[RESULT:[^ ]+]] = "onnx.Reshape"(%[[TRANSPOSE]], %[[OUT_SHAPE]]) {allowzero = 0 : si64}
// CHECK-SAME: : (tensor<1x2x2x2x2x3xf32>, tensor<4xi64>) -> tensor<1x8x2x3xf32>
// CHECK-NEXT: return %[[RESULT]] : tensor<1x8x2x3xf32>
// CHECK-NEXT: }

func.func @crd_block_three(%arg0: tensor<0x2x6x12xf32>) -> tensor<0x18x2x4xf32> {
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 3 : si64, mode = "CRD"} : (tensor<0x2x6x12xf32>) -> tensor<0x18x2x4xf32>
  return %0 : tensor<0x18x2x4xf32>
}

// DEFAULT-LABEL: func.func @crd_block_three(
// DEFAULT-NEXT: %[[NATIVE:[^ ]+]] = "onnx.SpaceToDepth"(%arg0) {blocksize = 3 : si64, mode = "CRD"} : (tensor<0x2x6x12xf32>) -> tensor<0x18x2x4xf32>
// DEFAULT-NEXT: return %[[NATIVE]] : tensor<0x18x2x4xf32>
// DEFAULT-NEXT: }

// CHECK-LABEL: func.func @crd_block_three(
// CHECK-SAME: %[[INPUT:[^:]+]]: tensor<0x2x6x12xf32>) -> tensor<0x18x2x4xf32> {
// CHECK-DAG: %[[SPLIT_SHAPE:[^ ]+]] = onnx.Constant dense<[0, 2, 2, 3, 4, 3]> : tensor<6xi64>
// CHECK-DAG: %[[OUT_SHAPE:[^ ]+]] = onnx.Constant dense<[0, 18, 2, 4]> : tensor<4xi64>
// CHECK: %[[SPLIT:[^ ]+]] = "onnx.Reshape"(%[[INPUT]], %[[SPLIT_SHAPE]]) {allowzero = 1 : si64}
// CHECK-SAME: : (tensor<0x2x6x12xf32>, tensor<6xi64>) -> tensor<0x2x2x3x4x3xf32>
// CHECK-NEXT: %[[TRANSPOSE:[^ ]+]] = "onnx.Transpose"(%[[SPLIT]]) {perm = [0, 1, 3, 5, 2, 4]}
// CHECK-SAME: : (tensor<0x2x2x3x4x3xf32>) -> tensor<0x2x3x3x2x4xf32>
// CHECK-NEXT: %[[RESULT:[^ ]+]] = "onnx.Reshape"(%[[TRANSPOSE]], %[[OUT_SHAPE]]) {allowzero = 1 : si64}
// CHECK-SAME: : (tensor<0x2x3x3x2x4xf32>, tensor<4xi64>) -> tensor<0x18x2x4xf32>
// CHECK-NEXT: return %[[RESULT]] : tensor<0x18x2x4xf32>
// CHECK-NEXT: }

func.func @dynamic(%arg0: tensor<1x2x?x6xf32>) -> tensor<1x8x?x3xf32> {
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64, mode = "DCR"} : (tensor<1x2x?x6xf32>) -> tensor<1x8x?x3xf32>
  return %0 : tensor<1x8x?x3xf32>
}

// DEFAULT-LABEL: func.func @dynamic
// DEFAULT: "onnx.SpaceToDepth"
// CHECK-LABEL: func.func @dynamic
// CHECK: "onnx.SpaceToDepth"

func.func @quantized(%arg0: tensor<1x2x4x6x!quant.uniform<u8:f32, 0.5:0>>) -> tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>> {
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64} : (tensor<1x2x4x6x!quant.uniform<u8:f32, 0.5:0>>) -> tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>>
  return %0 : tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>>
}

// DEFAULT-LABEL: func.func @quantized
// DEFAULT: "onnx.SpaceToDepth"
// CHECK-LABEL: func.func @quantized
// CHECK: "onnx.SpaceToDepth"

func.func @quantized_result(%arg0: tensor<1x2x4x6xf32>) -> tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>> {
  %0 = "onnx.SpaceToDepth"(%arg0) {blocksize = 2 : si64} : (tensor<1x2x4x6xf32>) -> tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>>
  return %0 : tensor<1x8x2x3x!quant.uniform<u8:f32, 0.5:0>>
}

// DEFAULT-LABEL: func.func @quantized_result
// DEFAULT: "onnx.SpaceToDepth"
// CHECK-LABEL: func.func @quantized_result
// CHECK: "onnx.SpaceToDepth"
