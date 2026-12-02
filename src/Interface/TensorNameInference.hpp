// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <memory>
#include <utility>

#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/OpDefinition.h>

namespace onnx_mlir {

/// Base class that represents Transformations applied on an original ONNX
/// Tensor to obtain respective tensor in the modified graph
class Transform {
public:
  /// Enum to allow LLVM-style casting with isa<>, dyn_cast<> etc.
  enum class Kind {
    Reshape,
    Transpose,
    Pad,
    Slice,
    Tile,
    Dequantize,
    Quantize,
    List,
    MultiUseConflict,
    IntegerCast,
    Cast,
  };

  Transform(
      Kind k, mlir::ArrayRef<int64_t> inShape, mlir::ArrayRef<int64_t> outShape)
      : kind(k), inShape(inShape), outShape(outShape) {}

  // Attribute conversion
  [[nodiscard]] virtual mlir::Attribute toAttr(
      mlir::MLIRContext *context) const = 0;

  /// Create an inverse when available; otherwise return nullptr. Callers
  /// must check availability before dereferencing or creating inverse IR.
  [[nodiscard]] virtual std::unique_ptr<Transform> invert() const = 0;

  virtual ~Transform() = default;

  [[nodiscard]] Kind getKind() const { return kind; };

  /// Whether shape vectors describe ranked tensors. In particular, an empty
  /// vector is a scalar only when this returns true. Legacy transforms are
  /// ranked; typed transforms can retain an unranked tensor correspondence.
  [[nodiscard]] virtual bool hasRankedShape() const { return true; }

  /// Return the recorded endpoint element types for a typed conversion.
  /// Shape-only transforms leave both types unspecified.
  [[nodiscard]] virtual std::pair<mlir::Type, mlir::Type>
  getElementTypeTransition() const {
    return {};
  }

  /// Check one step against its two fully static shapes. The history
  /// validator checks agreement between neighboring steps and the endpoint.
  [[nodiscard]] virtual bool isValidStaticMapping() const {
    return inShape == outShape;
  }

  /// Whether this validated step leaves every value and coordinate unchanged.
  /// The history normalizer may omit identity steps.
  [[nodiscard]] virtual bool isIdentity() const { return false; }

  [[nodiscard]] mlir::ArrayRef<int64_t> getInShape() const { return inShape; }
  [[nodiscard]] mlir::ArrayRef<int64_t> getOutShape() const { return outShape; }

private:
  const Kind kind;

protected:
  mlir::SmallVector<int64_t> inShape;
  mlir::SmallVector<int64_t> outShape;
};

} // namespace onnx_mlir

#include "src/Interface/TensorNameInference.hpp.inc"
