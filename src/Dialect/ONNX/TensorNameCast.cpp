// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#include "src/Dialect/ONNX/TensorNameCast.hpp"
#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Quant/IR/QuantTypes.h>
#include <mlir/IR/Builders.h>

using namespace mlir;
namespace onnx_mlir {
namespace {

SmallVector<int64_t> rankedShape(TensorType type) {
  if (auto ranked = dyn_cast<RankedTensorType>(type))
    return SmallVector<int64_t>(ranked.getShape());
  return {};
}

bool compatibleShapes(TensorType input, TensorType output) {
  if (!input || !output)
    return false;
  auto from = dyn_cast<RankedTensorType>(input);
  auto to = dyn_cast<RankedTensorType>(output);
  if (!from || !to)
    return true;
  if (from.getRank() != to.getRank())
    return false;
  return llvm::all_of(
      llvm::zip_equal(from.getShape(), to.getShape()), [](auto dimensions) {
        auto [input, output] = dimensions;
        return ShapedType::isDynamic(input) || ShapedType::isDynamic(output) ||
               input == output;
      });
}

// Policy describes the operation, not its debug annotations or a numerical
// legality proof. Types carry the target; there is no duplicate `to` field.
bool validPolicy(DictionaryAttr policy) {
  if (!policy)
    return false;
  auto op = policy.getAs<StringAttr>("op");
  auto version = policy.getAs<IntegerAttr>("version");
  if (!op || !version || !version.getValue().isSignedIntN(64))
    return false;
  int64_t versionNumber = version.getValue().getSExtValue();
  if (op.getValue() == "onnx.Cast") {
    auto saturate = policy.getAs<IntegerAttr>("saturate");
    return policy.size() == 3 && versionNumber == 21 && saturate &&
           saturate.getValue().isSignedIntN(64) &&
           (saturate.getValue().isZero() ||
               saturate.getValue().getSExtValue() == 1);
  }
  if (op.getValue() == "onnx.XFECast") {
    auto rounding = policy.getAs<StringAttr>("round_mode");
    auto saturation = policy.getAs<StringAttr>("saturation_mode");
    auto nan = policy.getAs<StringAttr>("nan_mode");
    return policy.size() == 5 && versionNumber == 1 && rounding && saturation &&
           nan &&
           llvm::is_contained({"nearest_even", "nearest_away", "toward_zero",
                                  "toward_positive", "toward_negative"},
               rounding.getValue()) &&
           llvm::is_contained(
               {"none", "finite", "neg_finite"}, saturation.getValue()) &&
           llvm::is_contained({"propagate", "unspecified"}, nan.getValue());
  }
  // This contract denotes the pinned compiler's TOSA cast semantics,
  // including its signed/unsigned extensions. It is not an ONNX Cast alias.
  return op.getValue() == "tosa.cast" && policy.size() == 2 &&
         versionNumber == 1;
}

} // namespace

CastTransform::CastTransform(
    TensorType inputType, TensorType outputType, DictionaryAttr policy)
    : Transform(Kind::Cast, rankedShape(inputType), rankedShape(outputType)),
      inputType(inputType), outputType(outputType), policy(policy) {}

std::unique_ptr<CastTransform> CastTransform::createForProvedCorrespondence(
    TensorType inputType, TensorType outputType, DictionaryAttr policy) {
  if (!compatibleShapes(inputType, outputType) || !validPolicy(policy))
    return nullptr;
  if (inputType.getContext() != outputType.getContext() ||
      inputType.getContext() != policy.getContext())
    return nullptr;
  return std::unique_ptr<CastTransform>(
      new CastTransform(inputType, outputType, policy));
}

DictionaryAttr CastTransform::getONNXCastPolicy(
    MLIRContext *context, int64_t saturate) {
  Builder builder(context);
  return builder.getDictionaryAttr({builder.getNamedAttr("op",
                                        builder.getStringAttr("onnx.Cast")),
      builder.getNamedAttr("version", builder.getI64IntegerAttr(21)),
      builder.getNamedAttr("saturate", builder.getI64IntegerAttr(saturate))});
}

std::unique_ptr<CastTransform> CastTransform::fromActualOp(Operation *op) {
  if (!op || op->getNumOperands() != 1 || op->getNumResults() != 1)
    return nullptr;
  auto input = dyn_cast<TensorType>(op->getOperand(0).getType());
  auto output = dyn_cast<TensorType>(op->getResult(0).getType());
  if (!input || !output)
    return nullptr;
  Type attributeTarget = output.getElementType();
  if (auto quantized = dyn_cast<quant::QuantizedType>(attributeTarget))
    attributeTarget = quantized.getExpressedType();
  StringRef name = op->getName().getStringRef();
  Builder builder(op->getContext());
  DictionaryAttr policy;
  if (name == "onnx.Cast") {
    auto to = op->getAttrOfType<TypeAttr>("to");
    if (!to || to.getValue() != attributeTarget)
      return nullptr;
    int64_t saturate = 1;
    if (Attribute raw = op->getAttr("saturate")) {
      auto value = dyn_cast<IntegerAttr>(raw);
      if (!value || !value.getValue().isSignedIntN(64))
        return nullptr;
      saturate = value.getValue().getSExtValue();
    }
    policy = getONNXCastPolicy(op->getContext(), saturate);
  } else if (name == "onnx.XFECast") {
    auto to = op->getAttrOfType<TypeAttr>("to");
    if (!to || to.getValue() != attributeTarget)
      return nullptr;
    SmallVector<NamedAttribute> attrs{
        builder.getNamedAttr("op", builder.getStringAttr(name)),
        builder.getNamedAttr("version", builder.getI64IntegerAttr(1))};
    for (StringRef key : {"round_mode", "saturation_mode", "nan_mode"}) {
      auto value = op->getAttrOfType<StringAttr>(key);
      if (!value)
        return nullptr;
      attrs.push_back(builder.getNamedAttr(key, value));
    }
    policy = builder.getDictionaryAttr(attrs);
  } else if (name == "tosa.cast") {
    policy = builder.getDictionaryAttr(
        {builder.getNamedAttr("op", builder.getStringAttr(name)),
            builder.getNamedAttr("version", builder.getI64IntegerAttr(1))});
  } else {
    return nullptr;
  }
  return createForProvedCorrespondence(input, output, policy);
}

bool CastTransform::isValidRecord(ArrayAttr record) {
  if (!record || record.size() != 4)
    return false;
  auto tag = dyn_cast<StringAttr>(record[0]);
  auto input = dyn_cast<TypeAttr>(record[1]);
  auto output = dyn_cast<TypeAttr>(record[2]);
  auto policy = dyn_cast<DictionaryAttr>(record[3]);
  if (!tag || tag.getValue() != "Cast" || !input || !output)
    return false;
  return compatibleShapes(dyn_cast<TensorType>(input.getValue()),
             dyn_cast<TensorType>(output.getValue())) &&
         validPolicy(policy);
}

std::unique_ptr<CastTransform> CastTransform::fromRecord(ArrayAttr record) {
  if (!isValidRecord(record))
    return nullptr;
  return createForProvedCorrespondence(
      cast<TensorType>(cast<TypeAttr>(record[1]).getValue()),
      cast<TensorType>(cast<TypeAttr>(record[2]).getValue()),
      cast<DictionaryAttr>(record[3]));
}

Attribute CastTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(
      context, {StringAttr::get(context, "Cast"), TypeAttr::get(inputType),
                   TypeAttr::get(outputType), policy});
}

std::unique_ptr<Transform> CastTransform::invert() const { return nullptr; }

Type CastTransform::getToAttributeType() const {
  Type target = getToDType();
  if (auto quantized = dyn_cast<quant::QuantizedType>(target))
    return quantized.getExpressedType();
  return target;
}

bool CastTransform::hasRankedShape() const {
  return isa<RankedTensorType>(inputType) && isa<RankedTensorType>(outputType);
}

} // namespace onnx_mlir
