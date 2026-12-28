/*
 * SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
 */

//===--------------------- FrontendDialectHelper.hpp ----------------------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
// Helper methods for handling input ONNX models.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_FRONTEND_HELPER_H
#define ONNX_MLIR_FRONTEND_HELPER_H

#include "mlir/IR/BuiltinAttributeInterfaces.h"

#include "onnx/onnx_pb.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/MemoryBuffer.h"
#include <memory>
#include <string>

namespace onnx_mlir {

// Return a shared, read-only mapping for an external-data file. Concurrent
// calls reuse the mapping while any returned buffer or tensor slice owns it.
llvm::ErrorOr<std::shared_ptr<const llvm::MemoryBuffer>> getExternalDataFile(
    llvm::StringRef path);

// Decode an external byte range. The shared buffer remains owned by the
// resulting attribute.
// Invalid ranges or payload sizes return InvalidOnnxFormat and set
// errorMessage.
llvm::ErrorOr<mlir::ElementsAttr> externalTensorBytesToElmAttr(
    mlir::RankedTensorType type,
    std::shared_ptr<const llvm::MemoryBuffer> buffer, uint64_t offset,
    uint64_t length, std::string &errorMessage);

// Decode a caller-owned in-memory byte range. The decoder copies the data into
// the resulting attribute and does not retain the range.
llvm::ErrorOr<mlir::ElementsAttr> externalTensorBytesToElmAttr(
    mlir::RankedTensorType type, llvm::ArrayRef<char> bytes,
    std::string &errorMessage);

// Decode a TensorProto. Failures set errorMessage and return an existing
// compiler error code; malformed FP6 upper bits are warned about and masked.
llvm::ErrorOr<mlir::ElementsAttr> onnxTensorProtoToElmAttr(
    mlir::MLIRContext *ctx, const std::string &externalDataDir,
    const onnx::TensorProto &initializer, std::string &errorMessage);

} // namespace onnx_mlir
#endif
