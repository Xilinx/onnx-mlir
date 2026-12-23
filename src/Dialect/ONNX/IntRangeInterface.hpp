/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_INT_RANGE_INTERFACE_H
#define ONNX_MLIR_INT_RANGE_INTERFACE_H

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace onnx_mlir {

/// Attach external models of MLIR's InferIntRangeInterface to ONNX operations.
/// Tensor ranges summarize all integer elements of a value. Register this
/// extension with each context that consumes these models.
void registerONNXIntRangeInterfaceExternalModels(
    mlir::DialectRegistry &registry);

} // namespace onnx_mlir

#endif
