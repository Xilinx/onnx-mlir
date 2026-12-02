// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <cstdint>
#include <optional>

#include <mlir/IR/BuiltinAttributes.h>

namespace onnx_mlir::tensor_name {

std::optional<int64_t> checkedShapeProduct(llvm::ArrayRef<int64_t> shape);

bool isTransformRecord(mlir::Attribute attr);

void canonicalizeAlternatives(llvm::SmallVectorImpl<mlir::ArrayAttr> &records);

} // namespace onnx_mlir::tensor_name
