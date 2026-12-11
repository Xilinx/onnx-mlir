/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------- ONNXOps.hpp - ONNX Operations -------------------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
// This file defines ONNX operations in the MLIR operation set.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_ONNX_OPS_H
#define ONNX_MLIR_ONNX_OPS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "src/Dialect/ONNX/ONNXAttributes.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps/ShapeHelper.hpp"
#include "src/Dialect/ONNX/ONNXTraits.hpp"
#include "src/Dialect/ONNX/ONNXTypes.hpp"
#include "src/Interface/DeferredConstantOpInterface.hpp"
#include "src/Interface/DequantizationOpInterface.hpp"
#include "src/Interface/HasOnnxSubgraphOpInterface.hpp"
#include "src/Interface/ResultTypeInferenceOpInterface.hpp"
#include "src/Interface/SchemaFunctionOpInterface.hpp"
#include "src/Interface/ShapeInferenceOpInterface.hpp"
#include "src/Interface/StructuralOperandOpInterface.hpp"

namespace onnx {
class TensorProto;
}

namespace mlir {
// OpSet level supported by onnx-mlir
// To update all occurrence of the current ONNX opset, please grep
// "CURRENT_ONNX_OPSET" and update all locations accordingly.
static constexpr int CURRENT_ONNX_OPSET = 22;
} // end namespace mlir

#define GET_OP_CLASSES
#include "src/Dialect/ONNX/ONNXOps.hpp.inc"

namespace onnx_mlir {
// Returns the ONNX raw_data/external_data payload size. BOOL occupies one byte
// per element and sub-byte integers are packed across elements. Fails for
// unsupported element types, dynamic or overflowing shapes, or a result that
// cannot be represented by ONNX's signed length metadata.
mlir::FailureOr<uint64_t> getONNXTensorPayloadSize(mlir::RankedTensorType type);
mlir::FailureOr<uint64_t> getONNXTensorPayloadSize(
    const onnx::TensorProto &tensor);
} // namespace onnx_mlir
#endif
