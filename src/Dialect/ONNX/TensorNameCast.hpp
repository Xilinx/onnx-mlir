// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "src/Interface/TensorNameInference.hpp"
#include <mlir/IR/BuiltinTypes.h>

namespace onnx_mlir {

/// A typed reference conversion with its declared numerical contract.
/// Recording it establishes no claim that the conversion is lossless or has
/// an inverse. Full tensor types distinguish unranked tensors from scalars.
class CastTransform final : public Transform {
public:
  /// Validate the representation of a rewrite-adopted endpoint mapping.
  /// The caller owns numerical adequacy or any range/image proof. A rebuilt
  /// computation may adopt this Cast-like reference without a literal cast
  /// instruction or a claim of bitwise equality. Types alone establish neither.
  static std::unique_ptr<CastTransform> createForProvedCorrespondence(
      mlir::TensorType inputType, mlir::TensorType outputType,
      mlir::DictionaryAttr policy);
  /// Read only actual operand/result types and semantic operation attributes.
  static std::unique_ptr<CastTransform> fromActualOp(mlir::Operation *op);
  static std::unique_ptr<CastTransform> fromRecord(mlir::ArrayAttr record);
  static bool isValidRecord(mlir::ArrayAttr record);
  static mlir::DictionaryAttr getONNXCastPolicy(
      mlir::MLIRContext *context, int64_t saturate = 1);

  [[nodiscard]] mlir::Attribute toAttr(
      mlir::MLIRContext *context) const override;
  [[nodiscard]] std::unique_ptr<Transform> invert() const override;
  [[nodiscard]] bool hasRankedShape() const override;
  [[nodiscard]] mlir::TensorType getInputType() const { return inputType; }
  [[nodiscard]] mlir::TensorType getOutputType() const { return outputType; }
  [[nodiscard]] std::pair<mlir::Type, mlir::Type>
  getElementTypeTransition() const override {
    return {getFromDType(), getToDType()};
  }
  [[nodiscard]] mlir::Type getFromDType() const {
    return inputType.getElementType();
  }
  [[nodiscard]] mlir::Type getToDType() const {
    return outputType.getElementType();
  }
  /// The ONNX/XFE `to` attribute denotes the expressed type for a quantized
  /// tensor.
  [[nodiscard]] mlir::Type getToAttributeType() const;
  [[nodiscard]] mlir::DictionaryAttr getPolicy() const { return policy; }
  static bool classof(const Transform *transform) {
    return transform->getKind() == Kind::Cast;
  }

private:
  CastTransform(mlir::TensorType inputType, mlir::TensorType outputType,
      mlir::DictionaryAttr policy);
  mlir::TensorType inputType;
  mlir::TensorType outputType;
  mlir::DictionaryAttr policy;
};

} // namespace onnx_mlir
