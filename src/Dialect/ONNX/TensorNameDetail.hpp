// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <mlir/IR/BuiltinAttributes.h>

namespace onnx_mlir::tensor_name {

bool isTransformRecord(mlir::Attribute attr);

void canonicalizeAlternatives(llvm::SmallVectorImpl<mlir::ArrayAttr> &records);

} // namespace onnx_mlir::tensor_name
