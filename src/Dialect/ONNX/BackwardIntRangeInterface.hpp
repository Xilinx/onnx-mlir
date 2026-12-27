/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#ifndef ONNX_MLIR_BACKWARD_INT_RANGE_INTERFACE_H
#define ONNX_MLIR_BACKWARD_INT_RANGE_INTERFACE_H

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace onnx_mlir {

/// Attach external models of `InferBackwardIntRangeInterface` to ONNX
/// operations. Tensor ranges summarize all integer elements of a value.
/// Register this extension with each context that consumes backward range
/// inference.
void registerONNXBackwardIntRangeInterfaceExternalModels(
    mlir::DialectRegistry &registry);

/// Convenience helper registering both forward (`InferIntRangeInterface`) and
/// backward (`InferBackwardIntRangeInterface`) external models for ONNX ops.
void registerONNXAllIntRangeInterfaceExternalModels(
    mlir::DialectRegistry &registry);

} // namespace onnx_mlir

#endif // ONNX_MLIR_BACKWARD_INT_RANGE_INTERFACE_H
